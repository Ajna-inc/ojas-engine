//! Kernels of the SNAC 24 kHz decoder (`crate::snac`), compiled from one source. The dense
//! convolution, matrix product and overlap-add are the Kokoro runner's, copied under their own names.
//! Tensors are f32, channel-major `[channel][time]`; buffers first, then `int` / `float` constants.

pub const SRC: &str = r#"
// C[m][n] = sum_k A[m*sam + k*sak] * B[k*sbk + n*sbn], with the activation `leaky(bslope)` applied to
// every B element, then a bias per row (mode 1) or per column (mode 2), then `act` (1: tanh GELU).
// C is written at m * ldc + n.
extern "C" __global__ void snac_gemm(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
                                    const float* __restrict__ bias, int M, int N, int K, int sam, int sak, int sbk,
                                    int sbn, int ldc, int bias_mode, int act, float bslope) {
    __shared__ float As[8][65];
    __shared__ float Bs[8][65];
    int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    int bm = blockIdx.y * 64, bn = blockIdx.x * 64;
    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.f;
    for (int k0 = 0; k0 < K; k0 += 8) {
        for (int e = tid; e < 512; e += 256) {
            int m, kk;
            if (sak == 1) { m = e >> 3; kk = e & 7; } else { kk = e >> 6; m = e & 63; }
            int gm = bm + m, gk = k0 + kk;
            As[kk][m] = (gm < M && gk < K) ? A[(long long)gm * sam + (long long)gk * sak] : 0.f;
            int n, kb;
            if (sbk == 1) { n = e >> 3; kb = e & 7; } else { kb = e >> 6; n = e & 63; }
            int gn = bn + n, gkb = k0 + kb;
            float v = (gn < N && gkb < K) ? B[(long long)gkb * sbk + (long long)gn * sbn] : 0.f;
            if (v < 0.f) v *= bslope;
            Bs[kb][n] = v;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 8; kk++) {
            float a[4], b[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) a[i] = As[kk][ty + 16 * i];
            #pragma unroll
            for (int j = 0; j < 4; j++) b[j] = Bs[kk][tx + 16 * j];
            #pragma unroll
            for (int i = 0; i < 4; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int m = bm + ty + 16 * i, n = bn + tx + 16 * j;
            if (m < M && n < N) {
                float v = acc[i][j];
                if (bias_mode == 1) v += bias[m];
                else if (bias_mode == 2) v += bias[n];
                if (act == 1) v = 0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
                C[(long long)m * ldc + n] = v;
            }
        }
}

// 1-D convolution as an implicit GEMM. w is [cout][cin*kw]. The input element is first mapped by
// flags&4: v*sc[ci]+sh[ci]; then act 1: leaky(slope), act 2: Snake with alpha[ci]; positions outside
// the signal stay zero (padding comes after the activation). The result is
//   oscale * (acc + bias[co] + R[co*rld + t/rdiv]) (+ out) .
// flags: 1 bias, 2 R, 4 affine, 16 accumulate into out.
extern "C" __global__ void snac_conv(const float* __restrict__ x, const float* __restrict__ w, float* out,
                                    const float* __restrict__ bias, const float* __restrict__ R,
                                    const float* __restrict__ sc, const float* __restrict__ sh,
                                    const float* __restrict__ alpha, int cin, int cout, int kw, int stride,
                                    int pad, int dil, int tin, int tout, int xld, int ldc, int rld, int rdiv,
                                    int flags, int act, float slope, float oscale) {
    __shared__ float As[8][65];
    __shared__ float Bs[8][65];
    int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    int bm = blockIdx.y * 64, bn = blockIdx.x * 64;
    int K = cin * kw;
    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.f;
    for (int k0 = 0; k0 < K; k0 += 8) {
        for (int e = tid; e < 512; e += 256) {
            int kk = e & 7, m = e >> 3;
            int gm = bm + m, gk = k0 + kk;
            As[kk][m] = (gm < cout && gk < K) ? w[(long long)gm * K + gk] : 0.f;
            int n = e & 63, kb = e >> 6;
            int gn = bn + n, gkb = k0 + kb;
            float v = 0.f;
            if (gn < tout && gkb < K) {
                int ci = gkb / kw, tap = gkb - ci * kw;
                int ti = gn * stride + tap * dil - pad;
                if (ti >= 0 && ti < tin) {
                    v = x[(long long)ci * xld + ti];
                    if (flags & 4) v = v * sc[ci] + sh[ci];
                    if (act == 1) { if (v < 0.f) v *= slope; }
                    else if (act == 2) { float a = alpha[ci]; float s = sinf(a * v); v += s * s / a; }
                }
            }
            Bs[kb][n] = v;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 8; kk++) {
            float a[4], b[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) a[i] = As[kk][ty + 16 * i];
            #pragma unroll
            for (int j = 0; j < 4; j++) b[j] = Bs[kk][tx + 16 * j];
            #pragma unroll
            for (int i = 0; i < 4; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int m = bm + ty + 16 * i, n = bn + tx + 16 * j;
            if (m < cout && n < tout) {
                float v = acc[i][j];
                if (flags & 1) v += bias[m];
                if (flags & 2) v += R[(long long)m * rld + n / rdiv];
                v *= oscale;
                long long o = (long long)m * ldc + n;
                if (flags & 16) v += out[o];
                out[o] = v;
            }
        }
}

// The overlap-add of a transposed convolution computed as a GEMM: cols [cout*k][tin] to
// out [cout][tout+lp] (+bias, + R), with `lp` reflected samples in front.
extern "C" __global__ void snac_col2im(const float* __restrict__ cols, const float* __restrict__ bias,
                                      const float* __restrict__ R, float* out, int cout, int k, int s, int p,
                                      int tin, int tout, int lp, int has_r) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int w = tout + lp;
    if (i >= (long long)cout * w) return;
    int co = (int)(i / w), o = (int)(i % w);
    int to = o - lp;
    if (to < 0) to = -to;
    float v = bias[co];
    for (int kk = 0; kk < k; kk++) {
        int num = to + p - kk;
        if (num >= 0 && num % s == 0) {
            int ti = num / s;
            if (ti < tin) v += cols[((long long)co * k + kk) * tin + ti];
        }
    }
    if (has_r) v += R[i];
    out[i] = v;
}

// Depthwise convolution, one filter per channel (kernel kw, dilation dil, "same" padding), over x [C][T];
// the input is first passed through Snake with alpha[c] when `snake` is set.
extern "C" __global__ void snac_dw(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
                                   const float* __restrict__ alpha, float* out, int C, int T, int kw, int dil, int pad, int snake) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)C * T) return;
    int c = (int)(i / T), t = (int)(i % T);
    float a = snake ? alpha[c] : 0.f;
    float v = b[c];
    for (int k = 0; k < kw; k++) {
        int ti = t + k * dil - pad;
        if (ti >= 0 && ti < T) {
            float xv = x[(long long)c * T + ti];
            if (snake) { float s = sinf(a * xv); xv += s * s / (a + 1e-9f); }
            v += w[c * kw + k] * xv;
        }
    }
    out[i] = v;
}

// Snake in place on x [C][T].
extern "C" __global__ void snac_snake(float* x, const float* __restrict__ alpha, int C, int T) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)C * T) return;
    float a = alpha[i / T];
    float v = x[i];
    float s = sinf(a * v);
    x[i] = v + s * s / (a + 1e-9f);
}

__device__ __forceinline__ unsigned long long snac_mix(unsigned long long z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// x += noise[t] * h for x, h [C][T]; the noise is `nz` when `fixed` is set, else seeded Gaussian numbers drawn
// from (seed, stage, t) so a decode in chunks sees the same noise as one pass over the whole.
extern "C" __global__ void snac_noise_add(float* x, const float* __restrict__ h, const float* __restrict__ nz,
                                          int C, int T, int seed, int stage, int t0, int fixed) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)C * T) return;
    int t = (int)(i % T);
    float n;
    if (fixed) n = nz[t];
    else {
        unsigned long long k = ((unsigned long long)(unsigned)seed << 40) ^ ((unsigned long long)stage << 36) ^ (unsigned long long)(t0 + t);
        unsigned long long r1 = snac_mix(k), r2 = snac_mix(r1);
        float u1 = ((float)(r1 >> 40) + 0.5f) * (1.0f / 16777216.0f);
        float u2 = ((float)(r2 >> 40) + 0.5f) * (1.0f / 16777216.0f);
        n = sqrtf(-2.0f * logf(u1)) * cosf(6.2831853072f * u2);
    }
    x[i] += n * h[i];
}

// The quantiser's three levels summed: z[o][t] = sum_l (ob[l][o] + sum_j ow[l][o][j] * cb[l][code][j]),
// code = codes[l][t / stride_l]. Level l's codes start at `cofs[l]` in `codes`.
extern "C" __global__ void snac_quant(const unsigned* __restrict__ codes, const float* __restrict__ cb,
                                      const float* __restrict__ ow, const float* __restrict__ ob, float* z,
                                      int LD, int T, int CD, int CS, int s0, int s1, int s2, int o1, int o2) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)LD * T) return;
    int o = (int)(i / T), t = (int)(i % T);
    float acc = 0.f;
    for (int l = 0; l < 3; l++) {
        int stride = l == 0 ? s0 : (l == 1 ? s1 : s2);
        int off = l == 0 ? 0 : (l == 1 ? o1 : o2);
        unsigned c = codes[off + t / stride];
        const float* e = cb + ((long long)l * CS + c) * CD;
        const float* wr = ow + ((long long)l * LD + o) * CD;
        float v = ob[l * LD + o];
        for (int j = 0; j < CD; j++) v += wr[j] * e[j];
        acc += v;
    }
    z[i] = acc;
}

extern "C" __global__ void snac_tanh(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = tanhf(x[i]);
}
"#;
