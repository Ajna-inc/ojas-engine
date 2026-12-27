//! Kernels of the Mimi codec decoder (`crate::mimi`), used with the dense convolution and
//! matrix product of `crate::snac_kernels` (the source is joined to that one when compiled).
//! Convolution tensors are f32 `[channel][time]`; the transformer's are f32 `[time][channel]`.

pub const SRC: &str = r#"
// z[j][t] for j < 2D: rows [0, D) the semantic codebook's entry for codes[0][t], rows [D, 2D) the
// sum over the acoustic codebooks' entries (codes[1..Q]). books is [Q][CS][D].
extern "C" __global__ void mimi_lookup(const unsigned* __restrict__ codes, const float* __restrict__ books,
                                      float* z, int Q, int T, int D, int CS) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)2 * D * T) return;
    int j = (int)(i / T), t = (int)(i % T);
    int g = j / D, d = j % D;
    int q0 = g == 0 ? 0 : 1, q1 = g == 0 ? 1 : Q;
    float acc = 0.f;
    for (int q = q0; q < q1; q++) {
        unsigned c = codes[(long long)q * T + t];
        acc += books[((long long)q * CS + c) * D + d];
    }
    z[i] = acc;
}

// Depthwise causal 2x upsampling (kernel 4, stride 2): lat [C][T] to rows [2T][C]; prev[C] carries the
// last input of the stream and is updated.
extern "C" __global__ void mimi_upsample(const float* __restrict__ lat, const float* __restrict__ w,
                                        float* prev, float* rows, int C, int T) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float p = prev[c];
    float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int t = 0; t < T; t++) {
        float cur = lat[(long long)c * T + t];
        rows[(long long)(2 * t) * C + c] = cur * w0 + p * w2;
        rows[(long long)(2 * t + 1) * C + c] = cur * w1 + p * w3;
        p = cur;
    }
    prev[c] = p;
}

// LayerNorm with weight and bias over rows of C; one block per row.
extern "C" __global__ void mimi_ln(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
                                  float* out, int C, float eps) {
    __shared__ float red[32];
    const float* r = x + (long long)blockIdx.x * C;
    float s = 0.f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) s += r[i];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    float tot = 0.f;
    for (int i = 0; i < (int)(blockDim.x >> 5); i++) tot += red[i];
    float mean = tot / C;
    __syncthreads();
    float v = 0.f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) { float d = r[i] - mean; v += d * d; }
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float vt = 0.f;
    for (int i = 0; i < (int)(blockDim.x >> 5); i++) vt += red[i];
    float inv = rsqrtf(vt / C + eps);
    for (int i = threadIdx.x; i < C; i += blockDim.x)
        out[(long long)blockIdx.x * C + i] = (r[i] - mean) * inv * w[i] + b[i];
}

// qkv [T][3*H*HD] (q, k, v): rotary positions (split halves) on q and k in place, then k and v of
// position pos0 + t into the ring caches [R][H*HD].
extern "C" __global__ void mimi_rope_store(float* qkv, float* kc, float* vc, int pos0, int T, int R, int H, int HD, float theta) {
    int half = HD / 2;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)T * H * half) return;
    int t = (int)(i / (H * half)), rem = (int)(i % (H * half));
    int h = rem / half, d = rem % half;
    int W = H * HD;
    float* q = qkv + (long long)t * 3 * W + h * HD;
    float* k = q + W;
    float* v = k + W;
    float ang = (float)(pos0 + t) * powf(theta, -2.0f * d / HD);
    float s, c;
    sincosf(ang, &s, &c);
    float q0 = q[d], q1 = q[d + half], k0 = k[d], k1 = k[d + half];
    q[d] = q0 * c - q1 * s; q[d + half] = q0 * s + q1 * c;
    k[d] = k0 * c - k1 * s; k[d + half] = k0 * s + k1 * c;
    long long row = (long long)((pos0 + t) % R) * W + h * HD;
    kc[row + d] = k[d]; kc[row + d + half] = k[d + half];
    vc[row + d] = v[d]; vc[row + d + half] = v[d + half];
}

// Causal attention over the last `window` positions, one block per (t, head), HD threads.
extern "C" __global__ void mimi_attn(const float* __restrict__ qkv, const float* __restrict__ kc, const float* __restrict__ vc,
                                    float* out, int pos0, int R, int H, int HD, int window, float scale) {
    __shared__ float sc[512];
    __shared__ float qs[128];
    int t = blockIdx.x, h = blockIdx.y;
    int W = H * HD;
    int pos = pos0 + t;
    int lo = pos + 1 - window; if (lo < 0) lo = 0;
    int n = pos + 1 - lo;
    const float* q = qkv + (long long)t * 3 * W + h * HD;
    if (threadIdx.x < HD) qs[threadIdx.x] = q[threadIdx.x];
    __syncthreads();
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const float* kr = kc + (long long)((lo + j) % R) * W + h * HD;
        float a = 0.f;
        for (int d = 0; d < HD; d++) a += qs[d] * kr[d];
        sc[j] = a * scale;
    }
    __syncthreads();
    float m = -3.0e38f;
    for (int j = 0; j < n; j++) m = fmaxf(m, sc[j]);
    float z = 0.f;
    __syncthreads();
    if (threadIdx.x == 0) { for (int j = 0; j < n; j++) { sc[j] = expf(sc[j] - m); z += sc[j]; } sc[511] = z; }
    __syncthreads();
    z = sc[511];
    if (threadIdx.x < HD) {
        float a = 0.f;
        for (int j = 0; j < n; j++) a += sc[j] * vc[(long long)((lo + j) % R) * W + h * HD + threadIdx.x];
        out[(long long)t * W + h * HD + threadIdx.x] = a / z;
    }
}

// x += y * scale[i % C]
extern "C" __global__ void mimi_resid(float* x, const float* __restrict__ y, const float* __restrict__ scale, int n, int C) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i] * scale[i % C];
}

// exact GELU in place
extern "C" __global__ void mimi_gelu(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float v = x[i]; x[i] = 0.5f * v * (1.0f + erff(v * 0.70710678118f)); }
}

// rows [T][C] to channel-major [C][T]
extern "C" __global__ void mimi_to_cm(const float* __restrict__ rows, float* cm, int C, int T) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)C * T) return;
    int c = (int)(i / T), t = (int)(i % T);
    cm[i] = rows[(long long)t * C + c];
}

// xe [C][h + t] = [hist | x] with an optional ELU on x (the history already holds activated values); x [C][t], hist [C][h].
extern "C" __global__ void mimi_pack(const float* __restrict__ x, const float* __restrict__ hist, float* xe, int C, int t, int h, int elu) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int te = h + t;
    if (i >= (long long)C * te) return;
    int c = (int)(i / te), j = (int)(i % te);
    float v;
    if (j < h) v = hist[(long long)c * h + j];
    else { v = x[(long long)c * t + (j - h)]; if (elu && v < 0.f) v = expf(v) - 1.0f; }
    xe[i] = v;
}

// hist [C][h] = the last h columns of xe [C][h + t]
extern "C" __global__ void mimi_save_hist(const float* __restrict__ xe, float* hist, int C, int t, int h) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)C * h) return;
    int c = (int)(i / h), j = (int)(i % h);
    hist[i] = xe[(long long)c * (h + t) + t + j];
}

extern "C" __global__ void mimi_elu(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && x[i] < 0.f) x[i] = expf(x[i]) - 1.0f;
}

// Overlap-add of a causal transposed convolution with kernel K = 2s computed as a product: cols [co*K][t]
// to out [co][t*s] (+ bias, + the previous chunk's tail); the K - s samples beyond go to tail_out.
extern "C" __global__ void mimi_col2im(const float* __restrict__ cols, const float* __restrict__ bias,
                                      const float* __restrict__ tail_in, float* out, float* tail_out,
                                      int co, int K, int s, int t, int has_tail) {
    int keep = K - s, tn = t * s, w = tn + keep;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)co * w) return;
    int c = (int)(i / w), o = (int)(i % w);
    float v = 0.f;
    for (int kk = 0; kk < K; kk++) {
        int num = o - kk;
        if (num >= 0 && num % s == 0) {
            int ti = num / s;
            if (ti < t) v += cols[((long long)c * K + kk) * t + ti];
        }
    }
    if (o < tn) {
        v += bias[c];
        if (has_tail && o < keep) v += tail_in[(long long)c * keep + o];
        out[(long long)c * tn + o] = v;
    } else {
        tail_out[(long long)c * keep + (o - tn)] = v;
    }
}

extern "C" __global__ void mimi_copy(const float* __restrict__ a, float* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = a[i];
}
"#;
