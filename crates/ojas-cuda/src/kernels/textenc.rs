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

// Gemma's attention: q is [rows][heads][hd] (rotated), k and v [rows][kv_heads][hd]. Query
// `row` reads keys lo..hi: up to its own position and below `real` (the rows from `real` on are
// masked, which is the reference implementation's end of the prompt), from `start` (the rows before it are left
// padding, whose own queries read the padding before them) and, with `window`, at most the
// last `window` of them. The logits are scaled by `scale`. One block per (row, head).
extern "C" __global__ void __launch_bounds__(256) te_gemma_attention(const float* q, const float* k,
    const float* v, float* out, unsigned hd, unsigned heads, unsigned kv_heads, unsigned rows,
    unsigned start, unsigned real, unsigned window, float scale) {
    __shared__ float prob[4096];
    __shared__ float part[8];
    const unsigned row = blockIdx.x, head = blockIdx.y, kvh = head / (heads / kv_heads);
    const unsigned hi = real < row + 1 ? real : row + 1;
    unsigned lo = 0;
    if (row >= start) {
        lo = start;
        if (window > 0 && row + 1 > window && row + 1 - window > lo) lo = row + 1 - window;
    }
    const unsigned tid = threadIdx.x, ts = blockDim.x;
    float* to = out + ((unsigned long long)row * heads + head) * hd;
    if (lo >= hi) {
        for (unsigned d = tid; d < hd; d += ts) to[d] = 0.0f;
        return;
    }
    const float* qr = q + ((unsigned long long)row * heads + head) * hd;
    for (unsigned j = lo + tid; j < hi; j += ts) {
        const float* kr = k + ((unsigned long long)j * kv_heads + kvh) * hd;
        float s = 0.0f;
        for (unsigned d = 0; d < hd; d++) s += qr[d] * kr[d];
        prob[j - lo] = s * scale;
    }
    __syncthreads();
    float mx = -3.4e38f;
    for (unsigned j = tid; j < hi - lo; j += ts) mx = fmaxf(mx, prob[j]);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((tid & 31) == 0) part[tid >> 5] = mx;
    __syncthreads();
    for (unsigned w = 0; w < (ts >> 5); w++) mx = fmaxf(mx, part[w]);
    __syncthreads();
    float sum = 0.0f;
    for (unsigned j = tid; j < hi - lo; j += ts) { float p = expf(prob[j] - mx); prob[j] = p; sum += p; }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if ((tid & 31) == 0) part[tid >> 5] = sum;
    __syncthreads();
    sum = 0.0f;
    for (unsigned w = 0; w < (ts >> 5); w++) sum += part[w];
    for (unsigned d = tid; d < hd; d += ts) {
        float acc = 0.0f;
        for (unsigned j = lo; j < hi; j++) acc += prob[j - lo] * v[((unsigned long long)j * kv_heads + kvh) * hd + d];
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

// One query row of a gated attention layer's projection holds each head's query and then its
// gate: split them into q and gate, each [rows][heads][hd].
extern "C" __global__ void te_split_gate(const float* qg, float* q, float* gate, unsigned hd, unsigned total) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const unsigned e = i % hd, head = i / hd;
    q[i] = qg[(unsigned long long)head * 2 * hd + e];
    gate[i] = qg[(unsigned long long)head * 2 * hd + hd + e];
}

// x *= sigmoid(g)
extern "C" __global__ void te_sigmoid_mul(float* x, const float* g, unsigned total) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) x[i] *= 1.0f / (1.0f + expf(-g[i]));
}

// y[r][j] = x[r] . w[j] for a few output columns (n <= a few dozen) of f32 weights: one block a
// row, one warp a column at a time.
extern "C" __global__ void __launch_bounds__(256) te_small_mm(const float* x, const float* w, float* y,
    unsigned k, unsigned n) {
    const float* xr = x + (unsigned long long)blockIdx.x * k;
    for (unsigned j = threadIdx.x >> 5; j < n; j += 8) {
        const float* wr = w + (unsigned long long)j * k;
        float s = 0.0f;
        for (unsigned i = threadIdx.x & 31; i < k; i += 32) s += xr[i] * wr[i];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if ((threadIdx.x & 31) == 0) y[(unsigned long long)blockIdx.x * n + j] = s;
    }
}

// The causal depthwise convolution of the gated delta-rule layers, then SiLU: x is [rows][c], w
// [c][kk]; tap j of channel ch meets the row kk - 1 - j before the output's.
extern "C" __global__ void te_gdn_conv(const float* x, const float* w, float* out, unsigned rows, unsigned c, unsigned kk) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (unsigned long long)rows * c) return;
    const unsigned t = i / c, ch = i % c;
    float acc = 0.0f;
    for (unsigned j = 0; j < kk; j++) {
        if (t + j + 1 >= kk) acc += w[ch * kk + j] * x[(unsigned long long)(t + j + 1 - kk) * c + ch];
    }
    out[i] = acc / (1.0f + expf(-acc));
}

__device__ float te_block_sum128(float v, float* red) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    return red[0] + red[1] + red[2] + red[3];
}

// The gated delta rule, one block a value head, a thread a column of its 128 x 128 state (kept in
// registers). qkv is [rows][c] after the convolution (q, k, then v); a and b are [rows][hv];
// neg_exp_a is -exp(A_log) and dt_bias [hv]. Key heads are shared by hv / hk value heads. out is
// [rows][hv][128].
extern "C" __global__ void __launch_bounds__(128) te_gdn_delta(const float* qkv, const float* a, const float* b,
    const float* neg_exp_a, const float* dt_bias, float* out, unsigned rows, unsigned hk, unsigned hv, unsigned c) {
    __shared__ float qs[128], ks[128], red[4];
    const unsigned h = blockIdx.x, kh = h / (hv / hk), j = threadIdx.x, kd = hk * 128;
    float s[128];
    #pragma unroll
    for (int i = 0; i < 128; i++) s[i] = 0.0f;
    for (unsigned t = 0; t < rows; t++) {
        const float* row = qkv + (unsigned long long)t * c;
        const float qv = row[kh * 128 + j], kv = row[kd + kh * 128 + j], vv = row[2 * kd + h * 128 + j];
        const float qn = sqrtf(te_block_sum128(qv * qv, red)), kn = sqrtf(te_block_sum128(kv * kv, red));
        qs[j] = qv / fmaxf(qn, 1e-12f) * 0.08838834764831845f;
        ks[j] = kv / fmaxf(kn, 1e-12f);
        __syncthreads();
        const float ap = a[(unsigned long long)t * hv + h] + dt_bias[h];
        const float sp = ap > 20.0f ? ap : log1pf(expf(ap));
        const float decay = expf(neg_exp_a[h] * sp);
        const float beta = 1.0f / (1.0f + expf(-b[(unsigned long long)t * hv + h]));
        float mem = 0.0f;
        #pragma unroll
        for (int i = 0; i < 128; i++) { s[i] *= decay; mem += s[i] * ks[i]; }
        const float delta = (vv - mem) * beta;
        float o = 0.0f;
        #pragma unroll
        for (int i = 0; i < 128; i++) { s[i] += ks[i] * delta; o += s[i] * qs[i]; }
        out[((unsigned long long)t * hv + h) * 128 + j] = o;
        __syncthreads();
    }
}

// x = rms(x) * w * silu(z) over rows of d, in place; one block a row of at most 128 * k values.
extern "C" __global__ void __launch_bounds__(128) te_gated_rms(float* x, const float* z, const float* w, unsigned d, float eps) {
    __shared__ float red[4];
    float* r = x + (unsigned long long)blockIdx.x * d;
    const float* zr = z + (unsigned long long)blockIdx.x * d;
    float sq = 0.0f;
    for (unsigned i = threadIdx.x; i < d; i += blockDim.x) sq += r[i] * r[i];
    sq = te_block_sum128(sq, red);
    const float inv = rsqrtf(sq / d + eps);
    for (unsigned i = threadIdx.x; i < d; i += blockDim.x) {
        const float g = zr[i];
        r[i] = r[i] * inv * w[i] * (g / (1.0f + expf(-g)));
    }
}

// Attention inside segments, no mask within one: row r reads the keys seg[2r] to seg[2r + 1] (rows are the
// vision tower's patches; a segment is a window or the whole picture). q, k, v and out are
// [rows][heads][hd], hd <= 128, q already scaled. Any number of keys: two passes, the second in chunks of 128.
extern "C" __global__ void __launch_bounds__(128) te_attention_seg(const float* q, const float* k, const float* v,
    const unsigned* seg, float* out, unsigned hd, unsigned heads) {
    __shared__ float qs[128], prob[128], red[4];
    const unsigned row = blockIdx.x, head = blockIdx.y, tid = threadIdx.x;
    const unsigned from = seg[2 * row], to = seg[2 * row + 1];
    const unsigned long long stride = (unsigned long long)heads * hd;
    if (tid < hd) qs[tid] = q[row * stride + head * hd + tid];
    __syncthreads();
    float mx = -3.4e38f;
    for (unsigned j = from + tid; j < to; j += 128) {
        const float* kr = k + j * stride + head * hd;
        float s = 0.0f;
        for (unsigned d = 0; d < hd; d++) s += qs[d] * kr[d];
        mx = fmaxf(mx, s);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((tid & 31) == 0) red[tid >> 5] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    float acc = 0.0f, sum = 0.0f;
    for (unsigned base = from; base < to; base += 128) {
        const unsigned j = base + tid;
        float p = 0.0f;
        if (j < to) {
            const float* kr = k + (unsigned long long)j * stride + head * hd;
            float s = 0.0f;
            for (unsigned d = 0; d < hd; d++) s += qs[d] * kr[d];
            p = expf(s - mx);
        }
        prob[tid] = p;
        __syncthreads();
        const unsigned count = min(128u, to - base);
        for (unsigned t = 0; t < count; t++) {
            sum += prob[t];
            if (tid < hd) acc += prob[t] * v[(unsigned long long)(base + t) * stride + head * hd + tid];
        }
        __syncthreads();
    }
    if (tid < hd) out[row * stride + head * hd + tid] = acc / sum;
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

pub const NAMES: &[&str] = &["te_attention", "te_gemma_attention", "te_scale", "te_quick_gelu", "mm_rope_part", "mm_addcmul", "mm_layernorm", "te_split_gate", "te_sigmoid_mul", "te_small_mm", "te_gdn_conv", "te_gdn_delta", "te_gated_rms", "te_attention_seg"];
