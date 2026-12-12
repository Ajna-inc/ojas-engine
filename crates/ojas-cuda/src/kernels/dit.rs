//! The diffusion transformer's own operators, over row-major `[rows, d]` f32 tensors. Modulation
//! vectors are per latent frame: row `r` uses table row `r / tpf`. The CPU reference of each is
//! in `ojas_diffusion::ltx::ops` / `rope`.
pub const BODY: &str = r#"
// out = rmsnorm(x) * (1 + scale[f]) + shift[f]; one block per row, warp partial sums.
extern "C" __global__ void dit_rms_adaln(const float* x, const float* scale,
    const float* shift, float* out, int d, int tpf, float eps) {
    int m = blockIdx.x, lid = threadIdx.x, ts = blockDim.x, lane = lid & 31, sg = lid >> 5;
    __shared__ float part[32];
    const float* xr = x + (long long)m * d;
    float* outr = out + (long long)m * d;
    float s = 0.0f;
    for (int i = lid; i < d; i += ts) { float v = xr[i]; s += v * v; }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if (lane == 0) part[sg] = s;
    __syncthreads();
    float tot = 0.0f;
    for (int j = 0; j < (ts >> 5); j++) tot += part[j];
    float inv = rsqrtf(tot / (float)d + eps);
    const float* sc = scale + (long long)(m / tpf) * d;
    const float* sh = shift + (long long)(m / tpf) * d;
    for (int i = lid; i < d; i += ts) outr[i] = xr[i] * inv * (1.0f + sc[i]) + sh[i];
}

// out = x * (1 + scale[f]) + shift[f]
extern "C" __global__ void dit_modulate(const float* x, const float* scale,
    const float* shift, float* out, unsigned d, unsigned tpf, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total) return;
    unsigned at = (g / d / tpf) * d + g % d;
    out[g] = x[g] * (1.0f + scale[at]) + shift[at];
}

// x += y * gate[f]
extern "C" __global__ void dit_addcmul(float* x, const float* y, const float* gate,
    unsigned d, unsigned tpf, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g < total) x[g] += y[g] * gate[(g / d / tpf) * d + g % d];
}

// Split-half rotary in place: inside a head, element i pairs with i + hd/2. cos and sin are
// [rows, heads * hd/2].
extern "C" __global__ void dit_rope_split(float* x, const float* cs, const float* sn,
    unsigned heads, unsigned hd, unsigned rows) {
    unsigned hh = hd / 2, per = heads * hh;
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= rows * per) return;
    unsigned row = g / per, rem = g % per, h = rem / hh, i = rem % hh;
    float* p = x + (unsigned long long)row * heads * hd + h * hd;
    float a = p[i], b = p[i + hh], c = cs[g], s = sn[g];
    p[i] = c * a - s * b;
    p[i + hh] = s * a + c * b;
}

// out[row, head, :] *= 2 * sigmoid(logits[row, head])
extern "C" __global__ void dit_head_gate(float* out, const float* logits,
    unsigned heads, unsigned hd, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total) return;
    float l = logits[g / hd];
    out[g] *= 2.0f / (1.0f + expf(-l));
}

// out[i * chunk + j] = in[off[i] + j * stride], or 0 where off[i] < 0. Convolutions gather
// their taps with it, pixel shuffles their sub-positions.
extern "C" __global__ void dit_gather(const float* in, const int* off, float* out,
    unsigned chunk, unsigned stride, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total) return;
    int o = off[g / chunk];
    out[g] = o < 0 ? 0.0f : in[(long long)o + (long long)(g % chunk) * stride];
}

// Group normalisation of [tokens, groups * gc] in place; one block per group, statistics over
// every token and the group's channels.
extern "C" __global__ void dit_group_norm(float* x, const float* w, const float* b,
    int tokens, int c, int gc, float eps) {
    int group = blockIdx.x, tid = threadIdx.x, ts = blockDim.x;
    __shared__ double sum[256];
    __shared__ double sq[256];
    float* base = x + group * gc;
    int n = tokens * gc;
    double s = 0.0, q = 0.0;
    for (int i = tid; i < n; i += ts) { double v = base[(long long)(i / gc) * c + i % gc]; s += v; q += v * v; }
    sum[tid] = s; sq[tid] = q;
    __syncthreads();
    for (int o = ts >> 1; o > 0; o >>= 1) {
        if (tid < o) { sum[tid] += sum[tid + o]; sq[tid] += sq[tid + o]; }
        __syncthreads();
    }
    double mean = sum[0] / n;
    double var = sq[0] / n - mean * mean;
    float m = (float)mean, inv = rsqrtf((float)(var > 0.0 ? var : 0.0) + eps);
    for (int i = tid; i < n; i += ts) {
        long long at = (long long)(i / gc) * c + i % gc;
        int ch = group * gc + i % gc;
        base[at] = (base[at] - m) * inv * w[ch] + b[ch];
    }
}

// out = silu(a + b); b may be null
extern "C" __global__ void dit_add_silu(const float* a, const float* b, float* out,
    int add, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total) return;
    float v = a[g] + (add ? b[g] : 0.0f);
    out[g] = v / (1.0f + expf(-v));
}

// x += sin(x * a[ch])^2 * ib[ch], channel-last
extern "C" __global__ void dit_snake(float* x, const float* a, const float* ib,
    unsigned c, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total) return;
    unsigned ch = g % c;
    float v = x[g];
    float s = sinf(v * a[ch]);
    x[g] = v + ib[ch] * s * s;
}

// x = clamp(x * s, lo, hi)
extern "C" __global__ void dit_scale_clamp(float* x, float s, float lo, float hi, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g < total) x[g] = fminf(fmaxf(x[g] * s, lo), hi);
}

// Depthwise upsampling by r of [len, c]: r * conv_transpose(replicate_pad(x, pad), f), from
// sample `left` of the full output on.
extern "C" __global__ void dit_fir_up(const float* x, const float* f, float* out, int c,
    int len, int k, int r, int pad, int left, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total) return;
    int ch = g % c, n = (int)(g / c) + left;
    int hi = n / r, lo = n - k + 1 > 0 ? (n - k + 1 + r - 1) / r : 0;
    float y = 0.0f;
    for (int i = lo; i <= hi && i < len + 2 * pad; i++) {
        int src = min(max(i - pad, 0), len - 1);
        y += x[(long long)src * c + ch] * f[n - i * r];
    }
    out[g] = (float)r * y;
}

// Depthwise low-pass of [len, c] with stride s over replicate padding of `left` samples.
extern "C" __global__ void dit_fir_down(const float* x, const float* f, float* out, int c,
    int len, int k, int s, int left, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total) return;
    int ch = g % c, m = g / c;
    float y = 0.0f;
    for (int j = 0; j < k; j++) {
        int src = min(max(m * s + j - left, 0), len - 1);
        y += x[(long long)src * c + ch] * f[j];
    }
    out[g] = y;
}

// out = a * b
extern "C" __global__ void dit_mul(const float* a, const float* b, float* out, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g < total) out[g] = a[g] * b[g];
}

// The normalised regular Hadamard rotation of size 256 (four 4x4 levels) over every run of
// 256 values; one block per run.
extern "C" __global__ void dit_hadamard256(const float* x, float* y) {
    __shared__ float a[256];
    __shared__ float b[256];
    const unsigned long long base = (unsigned long long)blockIdx.x * 256;
    const int i = threadIdx.x;
    a[i] = x[base + i];
    __syncthreads();
    float* from = a;
    float* to = b;
    for (int stride = 1; stride < 256; stride *= 4) {
        const int p = (i / stride) % 4, first = i - p * stride;
        float s = from[first] + from[first + stride] + from[first + 2 * stride] + from[first + 3 * stride];
        to[i] = 0.5f * s - from[first + (3 - p) * stride];
        __syncthreads();
        float* t = from; from = to; to = t;
    }
    y[base + i] = from[i];
}

// Attention of query `row`, at position `pos + row`, over the keys of the `window - 1`
// positions before it and its own, unscaled; `k` and `v` are indexed by position. Positions in
// [lo, hi) also see the rest of that range. One block per (row, head): scores first, then each
// thread sums its own dimensions.
extern "C" __global__ void dit_causal_attention(const float* q, const float* k, const float* v,
    float* out, unsigned hd, unsigned heads, unsigned kv_heads, unsigned window, unsigned pos,
    unsigned lo, unsigned hi) {
    __shared__ float prob[4096];
    __shared__ float part[8];
    const unsigned row = blockIdx.x, head = blockIdx.y, kvh = head / (heads / kv_heads);
    const unsigned at = pos + row;
    const unsigned first = at + 1 > window ? at + 1 - window : 0;
    const unsigned n = (at >= lo && at < hi ? hi : at + 1) - first;
    const float* qr = q + ((unsigned long long)row * heads + head) * hd;
    const unsigned tid = threadIdx.x, ts = blockDim.x;
    for (unsigned j = tid; j < n; j += ts) {
        const float* kr = k + ((unsigned long long)(first + j) * kv_heads + kvh) * hd;
        float s = 0.0f;
        for (unsigned d = 0; d < hd; d++) s += qr[d] * kr[d];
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
    float* or_ = out + ((unsigned long long)row * heads + head) * hd;
    for (unsigned d = tid; d < hd; d += ts) {
        float acc = 0.0f;
        for (unsigned j = 0; j < n; j++) acc += prob[j] * v[((unsigned long long)(first + j) * kv_heads + kvh) * hd + d];
        or_[d] = acc / sum;
    }
}
"#;

pub const NAMES: &[&str] = &["dit_rms_adaln", "dit_modulate", "dit_addcmul", "dit_rope_split", "dit_head_gate", "dit_gather", "dit_group_norm", "dit_add_silu", "dit_snake", "dit_scale_clamp", "dit_fir_up", "dit_fir_down", "dit_mul", "dit_hadamard256", "dit_causal_attention"];
