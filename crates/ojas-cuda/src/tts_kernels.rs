//! Kernels of the Kokoro text-to-speech runner (`crate::tts`), compiled from one source.
//!
//! Convention as everywhere in this crate: buffers first, then `int` / `float` constants
//! (floats cross as `f32::to_bits()`). Tensors are f32. Convolution tensors are
//! channel-major `[channel][time]`; token tensors are `[token][feature]`.

pub const SRC: &str = r#"
#define PI_F 3.14159265358979f

__device__ __forceinline__ float tts_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ float tts_block_sum(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    float r = 0.f;
    for (int i = 0; i < (int)(blockDim.x >> 5); i++) r += red[i];
    return r;
}

// C[m][n] = sum_k A[m*sam + k*sak] * B[k*sbk + n*sbn], with the activation `leaky(bslope)` applied to
// every B element, then a bias per row (mode 1) or per column (mode 2), then `act` (1: tanh GELU).
// C is written at m * ldc + n.
extern "C" __global__ void tts_gemm(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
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
extern "C" __global__ void tts_conv(const float* __restrict__ x, const float* __restrict__ w, float* out,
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

// Instance-norm statistics of every channel of x [C][T] with the style's scale and shift folded in:
// sc[c] = (1+gamma) / sqrt(var+eps), sh[c] = beta - mean*sc[c]; gamma and beta are fc[goff+c], fc[goff+C+c].
extern "C" __global__ void tts_stats(const float* __restrict__ x, const float* __restrict__ fc, float* scsh,
                                     int C, int T, int xld, int goff) {
    __shared__ float red[32];
    int c = blockIdx.x;
    const float* r = x + (long long)c * xld;
    float s = 0.f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) s += r[t];
    float mean = tts_block_sum(s, red) / (float)T;
    float v = 0.f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) { float d = r[t] - mean; v += d * d; }
    float var = tts_block_sum(v, red) / (float)T;
    if (threadIdx.x == 0) {
        float rstd = rsqrtf(var + 1e-5f);
        float g = (1.0f + fc[goff + c]) * rstd;
        scsh[c] = g;
        scsh[C + c] = fc[goff + C + c] - mean * g;
    }
}

// out = act(sc*x + sh): act 1 leaky(slope), 2 Snake(alpha)
extern "C" __global__ void tts_affine_act(const float* __restrict__ x, const float* __restrict__ sc,
                                          const float* __restrict__ sh, const float* __restrict__ alpha,
                                          float* out, int C, int T, int act, float slope) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)C * T) return;
    int c = (int)(i / T);
    float v = x[i] * sc[c] + sh[c];
    if (act == 1) { if (v < 0.f) v *= slope; }
    else if (act == 2) { float a = alpha[c]; float s = sinf(a * v); v += s * s / a; }
    out[i] = v;
}

// ConvTranspose1d with kernel 3, stride 2, padding 1, output padding 1 and one filter per channel.
extern "C" __global__ void tts_dw_convt(const float* __restrict__ x, const float* __restrict__ w,
                                        const float* __restrict__ b, float* out, int C, int T) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int To = 2 * T;
    if (i >= (long long)C * To) return;
    int c = (int)(i / To), to = (int)(i % To);
    float v = b[c];
    for (int kk = 0; kk < 3; kk++) {
        int num = to + 1 - kk;
        if (num >= 0 && (num & 1) == 0 && (num >> 1) < T) v += w[c * 3 + kk] * x[(long long)c * T + (num >> 1)];
    }
    out[i] = v;
}

// The overlap-add of a transposed convolution computed as a GEMM: cols [cout*k][tin] to
// out [cout][tout+lp] (+bias, + R), with `lp` reflected samples in front.
extern "C" __global__ void tts_col2im(const float* __restrict__ cols, const float* __restrict__ bias,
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

// Row layer norm over C of (x + R): out = norm * g + b, g from gamma (+1 when gplus).
// flags: 1 residual R, 2 affine, 4 gplus
extern "C" __global__ void tts_ln(const float* __restrict__ x, const float* __restrict__ R,
                                  const float* __restrict__ gamma, const float* __restrict__ beta, float* out,
                                  int C, int ldx, int ldo, int flags, float eps) {
    __shared__ float red[32];
    int row = blockIdx.x;
    const float* xr = x + (long long)row * ldx;
    const float* rr = R + (long long)row * ldx;
    float s = 0.f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) s += xr[c] + ((flags & 1) ? rr[c] : 0.f);
    float mean = tts_block_sum(s, red) / (float)C;
    float v = 0.f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float d = xr[c] + ((flags & 1) ? rr[c] : 0.f) - mean;
        v += d * d;
    }
    float rstd = rsqrtf(tts_block_sum(v, red) / (float)C + eps);
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float y = (xr[c] + ((flags & 1) ? rr[c] : 0.f) - mean) * rstd;
        if (flags & 2) y = y * ((flags & 4) ? 1.0f + gamma[c] : gamma[c]) + beta[c];
        out[(long long)row * ldo + c] = y;
    }
}

// LayerNorm over the channel axis of x [C][T] at every time step, then leaky(slope); in place.
extern "C" __global__ void tts_ln_cm(float* x, const float* __restrict__ gamma, const float* __restrict__ beta,
                                     int C, int T, float slope) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    float s = 0.f;
    for (int c = 0; c < C; c++) s += x[(long long)c * T + t];
    float mean = s / C, v = 0.f;
    for (int c = 0; c < C; c++) { float d = x[(long long)c * T + t] - mean; v += d * d; }
    float rstd = rsqrtf(v / C + 1e-5f);
    for (int c = 0; c < C; c++) {
        float y = (x[(long long)c * T + t] - mean) * rstd * gamma[c] + beta[c];
        x[(long long)c * T + t] = y < 0.f ? y * slope : y;
    }
}

// out[t][d] = table[ids[t]][d] (+ pos[t][d] + type[d] when pos is not null)
extern "C" __global__ void tts_gather(const float* __restrict__ table, const unsigned* __restrict__ ids,
                                      const float* __restrict__ pos, const float* __restrict__ typ, float* out,
                                      int T, int D, int has_pos) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)T * D) return;
    int t = (int)(i / D), d = (int)(i % D);
    float v = table[(long long)ids[t] * D + d];
    if (has_pos) v += pos[(long long)t * D + d] + typ[d];
    out[i] = v;
}

// out [C][R] = in [R][C]  (row strides ldi, ldo)
extern "C" __global__ void tts_transpose(const float* __restrict__ in, float* out, int R, int C, int ldi, int ldo) {
    __shared__ float tile[32][33];
    int x = blockIdx.x * 32 + threadIdx.x, y = blockIdx.y * 32 + threadIdx.y;
    for (int j = 0; j < 32; j += 8)
        if (x < C && y + j < R) tile[threadIdx.y + j][threadIdx.x] = in[(long long)(y + j) * ldi + x];
    __syncthreads();
    x = blockIdx.y * 32 + threadIdx.x;
    y = blockIdx.x * 32 + threadIdx.y;
    for (int j = 0; j < 32; j += 8)
        if (x < R && y + j < C) out[(long long)(y + j) * ldo + x] = tile[threadIdx.x][threadIdx.y + j];
}

// A copy of a row-major block: dst[r*ldd + c0d + c] = src[r*lds + c0s + c]
extern "C" __global__ void tts_copy2d(const float* __restrict__ src, float* dst, int rows, int cols, int lds,
                                      int ldd, int c0s, int c0d) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)rows * cols) return;
    int r = (int)(i / cols), c = (int)(i % cols);
    dst[(long long)r * ldd + c0d + c] = src[(long long)r * lds + c0s + c];
}

// dst[r][c0 + j] = v[j] for every row (the style columns of a token tensor)
extern "C" __global__ void tts_fill_cols(float* dst, const float* __restrict__ v, int rows, int ld, int c0, int n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)rows * n) return;
    int r = (int)(i / n), j = (int)(i % n);
    dst[(long long)r * ld + c0 + j] = v[j];
}

// dst[l][c] = src[tok[l]][c]  (rows gathered; src row stride lds, dst row stride ldd)
extern "C" __global__ void tts_expand_rows(const float* __restrict__ src, const unsigned* __restrict__ tok,
                                           float* dst, int L, int C, int lds, int ldd) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)L * C) return;
    int l = (int)(i / C), c = (int)(i % C);
    dst[(long long)l * ldd + c] = src[(long long)tok[l] * lds + c];
}

// dst[c][l] = src[c][tok[l]]
extern "C" __global__ void tts_expand_cols(const float* __restrict__ src, const unsigned* __restrict__ tok,
                                           float* dst, int L, int C, int T) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)L * C) return;
    int c = (int)(i / L), l = (int)(i % L);
    dst[i] = src[(long long)c * T + tok[l]];
}

// duration[t] = sum_j sigmoid(dp[t][j]) / speed
extern "C" __global__ void tts_duration(const float* __restrict__ dp, float* dur, int T, int n, float inv_speed) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    float s = 0.f;
    for (int j = 0; j < n; j++) s += tts_sigmoid(dp[t * n + j]);
    dur[t] = s * inv_speed;
}

// Multi-head attention over all positions (no mask). q, k, v have row stride ld, out ldo; 64 per head.
extern "C" __global__ void tts_attn(const float* __restrict__ q, const float* __restrict__ k,
                                    const float* __restrict__ v, float* out, int T, int ld, int ldo) {
    extern __shared__ float sm[];
    float* sc = sm;          // T scores
    float* qs = sm + T;      // 64
    __shared__ float red[32];
    int i = blockIdx.x, h = blockIdx.y;
    const int HD = 64;
    for (int d = threadIdx.x; d < HD; d += blockDim.x) qs[d] = q[(long long)i * ld + h * HD + d];
    __syncthreads();
    float mx = -3.0e38f;
    for (int j = threadIdx.x; j < T; j += blockDim.x) {
        const float* kr = k + (long long)j * ld + h * HD;
        float s = 0.f;
        for (int d = 0; d < HD; d++) s += qs[d] * kr[d];
        s *= 0.125f;
        sc[j] = s;
        mx = fmaxf(mx, s);
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
    __syncthreads();
    mx = red[0];
    for (int w = 1; w < (int)(blockDim.x >> 5); w++) mx = fmaxf(mx, red[w]);
    float z = 0.f;
    for (int j = threadIdx.x; j < T; j += blockDim.x) { float e = expf(sc[j] - mx); sc[j] = e; z += e; }
    float zsum = tts_block_sum(z, red);
    __syncthreads();
    if (threadIdx.x < HD) {
        float a = 0.f;
        for (int j = 0; j < T; j++) a += sc[j] * v[(long long)j * ld + h * HD + threadIdx.x];
        out[(long long)i * ldo + h * HD + threadIdx.x] = a / zsum;
    }
}

// One bidirectional LSTM layer, hidden size 256, one block per direction. gx is
// [T][2][1024] (input projections with both biases), whht [2][256][1024] (recurrent weights, input
// index major), output h at out[t*ldo + dir*256 + u], or channel-major out[(dir*256+u)*T + t] when cm.
extern "C" __global__ void __launch_bounds__(1024) tts_lstm(const float* __restrict__ gx, const float* __restrict__ whht, float* out,
                                    int T, int ldo, int cm) {
    __shared__ float hs[2][256];
    __shared__ float gs[1024];
    int dir = blockIdx.x, j = threadIdx.x;
    float c = 0.f;
    if (j < 256) { hs[0][j] = 0.f; hs[1][j] = 0.f; }
    __syncthreads();
    const float* wp = whht + (long long)dir * 256 * 1024 + j;
    int cur = 0;
    for (int step = 0; step < T; step++) {
        int t = dir ? T - 1 - step : step;
        float g = gx[((long long)t * 2 + dir) * 1024 + j];
        const float* h = hs[cur];
        #pragma unroll 16
        for (int k = 0; k < 256; k++) g += wp[(long long)k * 1024] * h[k];
        gs[j] = g;
        __syncthreads();
        if (j < 256) {
            float ig = tts_sigmoid(gs[j]), fg = tts_sigmoid(gs[256 + j]), gg = tanhf(gs[512 + j]),
                  og = tts_sigmoid(gs[768 + j]);
            c = fg * c + ig * gg;
            float hv = og * tanhf(c);
            hs[cur ^ 1][j] = hv;
            if (cm) out[((long long)dir * 256 + j) * T + t] = hv;
            else out[(long long)t * ldo + dir * 256 + j] = hv;
        }
        __syncthreads();
        cur ^= 1;
    }
}

// ---- the vocoder's excitation ------------------------------------------------------------------

__device__ __forceinline__ float tts_rad(const float* f0, int j, int h, const float* ini) {
    float v = (f0[j / 300] * (float)(h + 1)) / 24000.0f;
    float r = v - floorf(v);
    if (j == 0) r += ini[h];
    return r;
}

// Phase of harmonic h at every coarse point: the excitation's radians per sample, sampled at 1/300,
// summed in double, scaled back by 300. One block of one thread per harmonic.
extern "C" __global__ void tts_src_phase(const float* __restrict__ f0, const float* __restrict__ ini,
                                         float* phase, int m) {
    if (threadIdx.x != 0) return;
    int h = blockIdx.x, n = m * 300;
    double cum = 0.0;
    for (int i = 0; i < m; i++) {
        float p = fmaxf(((float)i + 0.5f) * 300.0f - 0.5f, 0.f);
        int i0 = min((int)floorf(p), n - 1), i1 = min(i0 + 1, n - 1);
        float l = p - (float)i0;
        float co = tts_rad(f0, i0, h, ini) * (1.0f - l) + tts_rad(f0, i1, h, ini) * l;
        cum += (double)co;
        phase[h * m + i] = ((float)cum * 2.0f) * PI_F * 300.0f;
    }
}

__device__ __forceinline__ unsigned tts_hash(unsigned x) {
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
    return x;
}

// har[j] = tanh(linear(sines * uv + noise)); noise from `given` [n][9] when has_given, else a hash.
extern "C" __global__ void tts_source(const float* __restrict__ f0, const float* __restrict__ phase,
                                      const float* __restrict__ lw, const float* __restrict__ lb,
                                      const float* __restrict__ given, float* har, int m, int n, int has_given,
                                      unsigned seed) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    float p = fmaxf(((float)j + 0.5f) * (1.0f / 300.0f) - 0.5f, 0.f);
    int i0 = min((int)floorf(p), m - 1), i1 = min(i0 + 1, m - 1);
    float l = p - (float)i0;
    bool voiced = f0[j / 300] > 10.0f;
    float uv = voiced ? 1.0f : 0.0f, amp = voiced ? 0.003f : 0.1f / 3.0f;
    float a = lb[0];
    for (int h = 0; h < 9; h++) {
        float ph = phase[h * m + i0] * (1.0f - l) + phase[h * m + i1] * l;
        float s = sinf(ph) * 0.1f;
        float nz;
        if (has_given) nz = given[(long long)j * 9 + h];
        else {
            unsigned a1 = tts_hash(seed ^ (unsigned)(j * 9 + h) * 2654435761u), a2 = tts_hash(a1 + 0x9e3779b9u);
            float u1 = ((float)(a1 >> 8) + 1.0f) * (1.0f / 16777217.0f), u2 = (float)(a2 >> 8) * (1.0f / 16777216.0f);
            nz = sqrtf(-2.0f * logf(u1)) * cosf(2.0f * PI_F * u2);
        }
        a += lw[h] * (s * uv + nz * amp);
    }
    har[j] = tanhf(a);
}

// STFT (n_fft 20, hop 5, periodic Hann, centred with reflect padding): out [22][frames], magnitudes
// then angles.
extern "C" __global__ void tts_stft(const float* __restrict__ x, float* out, int n, int frames) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 11 * frames) return;
    int b = idx / frames, f = idx % frames;
    float re = 0.f, im = 0.f;
    for (int i = 0; i < 20; i++) {
        int p = f * 5 + i - 10;
        if (p < 0) p = -p;
        if (p >= n) p = 2 * (n - 1) - p;
        float w = 0.5f - 0.5f * cosf(2.0f * PI_F * (float)i / 20.0f);
        float a = 2.0f * PI_F * (float)((b * i) % 20) / 20.0f;
        float v = x[p] * w;
        re += v * cosf(a);
        im -= v * sinf(a);
    }
    out[(long long)b * frames + f] = sqrtf(re * re + im * im);
    out[(long long)(11 + b) * frames + f] = atan2f(im, re);
}

// Inverse STFT of exp(post[0..11]) at the phase sin(post[11..22]); output n = 5*(frames-1) samples.
extern "C" __global__ void tts_istft(const float* __restrict__ post, float* out, int frames, int n) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= n) return;
    int p = q + 10;
    int f0 = max(0, (p - 19 + 4) / 5), f1 = min(frames - 1, p / 5);
    float y = 0.f, env = 0.f;
    for (int f = f0; f <= f1; f++) {
        int i = p - f * 5;
        if (i < 0 || i >= 20) continue;
        float w = 0.5f - 0.5f * cosf(2.0f * PI_F * (float)i / 20.0f);
        float acc = 0.f;
        for (int b = 0; b < 11; b++) {
            float mag = expf(post[(long long)b * frames + f]);
            float ph = sinf(post[(long long)(11 + b) * frames + f]);
            float a = 2.0f * PI_F * (float)((b * i) % 20) / 20.0f;
            float re = mag * cosf(ph), im = mag * sinf(ph);
            float term = (b == 0 || b == 10) ? re * cosf(a) : 2.0f * (re * cosf(a) - im * sinf(a));
            acc += term;
        }
        y += acc * (1.0f / 20.0f) * w;
        env += w * w;
    }
    out[q] = y / env;
}
"#;
