//! Text encoder attention. The rest of the encoders runs on the shared GEMMs and the
//! `ops`, `dit` and `na` kernels.

pub const BODY: &str = r#"
// Attention of query `row` over `keys` keys (with `causal`, only those up to its own
// position): q is [rows][heads][hd], k and v [rows][kv_heads][hd], unscaled. `bias`, when
// `has_bias`, is added to the logits: [heads][2 * rows - 1], indexed by key - query +
// rows - 1. One block per (row, head); keys <= 4096, hd <= 256.
extern "C" __global__ void __launch_bounds__(256) te_attention(const float* q, const float* k,
    const float* v, const float* bias, float* out, unsigned hd, unsigned heads,
    unsigned kv_heads, unsigned rows, unsigned keys, unsigned causal, unsigned has_bias) {
    __shared__ float prob[4096];
    __shared__ float part[8];
    const unsigned row = blockIdx.x, head = blockIdx.y, kvh = head / (heads / kv_heads);
    const unsigned n = causal && row + 1 < keys ? row + 1 : keys;
    const float* qr = q + ((unsigned long long)row * heads + head) * hd;
    const float* br = bias + (unsigned long long)head * (2 * rows - 1) + (rows - 1) - row;
    const unsigned tid = threadIdx.x, ts = blockDim.x;
    for (unsigned j = tid; j < n; j += ts) {
        const float* kr = k + ((unsigned long long)j * kv_heads + kvh) * hd;
        float s = 0.0f;
        for (unsigned d = 0; d < hd; d++) s += qr[d] * kr[d];
        if (has_bias) s += br[j];
        prob[j] = s;
    }
    __syncthreads();
    float mx = -3.4e38f;
    for (unsigned j = tid; j < n; j += ts) mx = fmaxf(mx, prob[j]);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((tid & 31) == 0) part[tid >> 5] = mx;
    __syncthreads();
    for (unsigned w = 0; w < (ts >> 5); w++) mx = fmaxf(mx, part[w]);
    __syncthreads();
    float sum = 0.0f;
    for (unsigned j = tid; j < n; j += ts) { float p = expf(prob[j] - mx); prob[j] = p; sum += p; }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if ((tid & 31) == 0) part[tid >> 5] = sum;
    __syncthreads();
    sum = 0.0f;
    for (unsigned w = 0; w < (ts >> 5); w++) sum += part[w];
    float* to = out + ((unsigned long long)row * heads + head) * hd;
    for (unsigned d = tid; d < hd; d += ts) {
        float acc = 0.0f;
        for (unsigned j = 0; j < n; j++) acc += prob[j] * v[((unsigned long long)j * kv_heads + kvh) * hd + d];
        to[d] = acc / sum;
    }
}

extern "C" __global__ void te_scale(float* x, unsigned total, float by) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) x[i] *= by;
}

// The GELU of OpenAI's CLIP: x sigmoid(1.702 x).
extern "C" __global__ void te_quick_gelu(float* x, unsigned total) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) x[i] = x[i] / (1.0f + expf(-1.702f * x[i]));
}

// Rotate the first `2 * pairs` entries of each of `heads` heads of a row, entry i with entry
// i + pairs, by the row's own angles: cs is [rows][2 * pairs] (the cosines, then the sines).
extern "C" __global__ void mm_rope_part(float* x, const float* cs, unsigned heads, unsigned hd,
    unsigned pairs, unsigned total) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const unsigned p = i % pairs, head = (i / pairs) % heads, row = i / (pairs * heads);
    const float c = cs[(unsigned long long)row * 2 * pairs + p], s = cs[(unsigned long long)row * 2 * pairs + pairs + p];
    float* h = x + ((unsigned long long)row * heads + head) * hd;
    const float a = h[p], b = h[p + pairs];
    h[p] = c * a - s * b;
    h[p + pairs] = c * b + s * a;
}

// x += scale * y, a scale for each of the `d` columns.
extern "C" __global__ void mm_addcmul(float* x, const float* y, const float* scale, unsigned d, unsigned total) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) x[i] += scale[i % d] * y[i];
}

// LayerNorm with weight and bias, one block a row (eps as given).
extern "C" __global__ void __launch_bounds__(256) mm_layernorm(const float* x, const float* w,
    const float* b, float* out, unsigned d, float eps) {
    __shared__ float part[8];
    const float* r = x + (unsigned long long)blockIdx.x * d;
    float* o = out + (unsigned long long)blockIdx.x * d;
    float sum = 0.0f;
    for (unsigned i = threadIdx.x; i < d; i += blockDim.x) sum += r[i];
    #pragma unroll
    for (int k = 16; k > 0; k >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, k);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sum;
    __syncthreads();
    sum = 0.0f;
    for (unsigned k = 0; k < (blockDim.x >> 5); k++) sum += part[k];
    const float mean = sum / d;
    __syncthreads();
    float sq = 0.0f;
    for (unsigned i = threadIdx.x; i < d; i += blockDim.x) { float t = r[i] - mean; sq += t * t; }
    #pragma unroll
    for (int k = 16; k > 0; k >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, k);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
    __syncthreads();
    sq = 0.0f;
    for (unsigned k = 0; k < (blockDim.x >> 5); k++) sq += part[k];
    const float inv = rsqrtf(sq / d + eps);
    for (unsigned i = threadIdx.x; i < d; i += blockDim.x) o[i] = (r[i] - mean) * inv * w[i] + b[i];
}
"#;

pub const NAMES: &[&str] = &["te_attention", "te_scale", "te_quick_gelu", "mm_rope_part", "mm_addcmul", "mm_layernorm"];
