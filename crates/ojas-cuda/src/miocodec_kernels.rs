//! Kernels of the MioCodec decoder on the card (`crate::miocodec`). Everything is f32, activations
//! `[time][channel]`; the shapes are small (a few hundred rows), so the kernels are plain tiled loops.

pub const SRC: &str = r#"
__device__ __forceinline__ float mio_silu(float x) { return x / (1.f + expf(-x)); }

// C[m][n] = A[m][k] . W[n][k] + bias[n]; ep 0: C = v; 1: C = res + gate[n] v (gate may be absent, then 1);
// 2: C = silu(v) * res; 3: C = res + v. `res` may be C itself.
extern "C" __global__ void __launch_bounds__(256) mio_gemm(const float* __restrict__ A, const float* __restrict__ W, const float* bias,
        const float* gate, const float* res, float* C, int M, int N, int K, int ep, int has_bias, int has_gate) {
    __shared__ float As[16][65];
    __shared__ float Ws[16][65];
    int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    int bm = blockIdx.y * 64, bn = blockIdx.x * 64;
    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.f;
    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int e = tid; e < 1024; e += 256) {
            int m = e >> 4, kk = e & 15;
            As[kk][m] = (bm + m < M && k0 + kk < K) ? A[(long long)(bm + m) * K + k0 + kk] : 0.f;
            Ws[kk][m] = (bn + m < N && k0 + kk < K) ? W[(long long)(bn + m) * K + k0 + kk] : 0.f;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 16; kk++) {
            float a[4], b[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) a[i] = As[kk][ty + 16 * i];
            #pragma unroll
            for (int j = 0; j < 4; j++) b[j] = Ws[kk][tx + 16 * j];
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
                float v = acc[i][j] + (has_bias ? bias[n] : 0.f);
                long long at = (long long)m * N + n;
                if (ep == 1) v = res[at] + (has_gate ? gate[n] : 1.f) * v;
                else if (ep == 2) v = mio_silu(v) * res[at];
                else if (ep == 3) v = res[at] + v;
                C[at] = v;
            }
        }
}

// LayerNorm over rows of width C, then optionally the weight and bias, then optionally x (1 + scale) + shift.
// grid rows, 256 threads. y may be x.
extern "C" __global__ void __launch_bounds__(256) mio_ln(const float* x, float* y, const float* w, const float* b, const float* shift,
        const float* scale, int C, float eps, int has_wb, int has_mod) {
    __shared__ float red[8];
    __shared__ float stat[2];
    const float* xr = x + (long long)blockIdx.x * C;
    float s = 0.f;
    for (int c = threadIdx.x; c < C; c += 256) s += xr[c];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) { float t = 0.f; for (int i = 0; i < 8; i++) t += red[i]; stat[0] = t / (float)C; }
    __syncthreads();
    float mean = stat[0];
    float v = 0.f;
    for (int c = threadIdx.x; c < C; c += 256) { float d = xr[c] - mean; v += d * d; }
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) { float t = 0.f; for (int i = 0; i < 8; i++) t += red[i]; stat[1] = rsqrtf(t / (float)C + eps); }
    __syncthreads();
    float inv = stat[1];
    float* yr = y + (long long)blockIdx.x * C;
    for (int c = threadIdx.x; c < C; c += 256) {
        float o = (xr[c] - mean) * inv;
        if (has_wb) o = o * w[c] + b[c];
        if (has_mod) o = o * (1.f + scale[c]) + shift[c];
        yr[c] = o;
    }
}

// Rotation of the adjacent pairs of the query and key columns of qkv [t][3 D] (D = heads * hd).
extern "C" __global__ void mio_rope(float* qkv, const float* inv_freq, int T, int D, int hd) {
    int half = hd / 2, per = D / hd * half;          // pairs per row of one of q, k
    long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= (long long)T * 2 * per) return;
    int t = e / (2 * per), r = e % (2 * per);
    int which = r / per, p = r % per;
    int h = p / half, i = p % half;
    float* x = qkv + (long long)t * 3 * D + which * D + h * hd + 2 * i;
    float s, c;
    sincosf((float)t * inv_freq[i], &s, &c);
    float a = x[0], b = x[1];
    x[0] = a * c - b * s;
    x[1] = a * s + b * c;
}

// Attention within `side` positions of each query. grid (T, heads), 128 threads, hd <= 128, window <= 128.
extern "C" __global__ void __launch_bounds__(128) mio_attn(const float* qkv, float* out, int T, int D, int hd, int side, float scale) {
    __shared__ float q[128];
    __shared__ float sc[129];
    int i = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    int lo = max(0, i - side), hi = min(T, i + side + 1);
    const float* base = qkv + (long long)i * 3 * D;
    if (tid < hd) q[tid] = base[h * hd + tid];
    __syncthreads();
    if (tid < hi - lo) {
        const float* k = qkv + (long long)(lo + tid) * 3 * D + D + h * hd;
        float s = 0.f;
        for (int d = 0; d < hd; d++) s += q[d] * k[d];
        sc[tid] = s * scale;
    }
    __syncthreads();
    if (tid == 0) {
        float m = -3.4e38f;
        for (int j = 0; j < hi - lo; j++) m = fmaxf(m, sc[j]);
        float sum = 0.f;
        for (int j = 0; j < hi - lo; j++) { float e = expf(sc[j] - m); sc[j] = e; sum += e; }
        sc[128] = sum;
    }
    __syncthreads();
    if (tid < hd) {
        float a = 0.f;
        for (int j = 0; j < hi - lo; j++) a += sc[j] * qkv[(long long)(lo + j) * 3 * D + 2 * D + h * hd + tid];
        out[(long long)i * D + h * hd + tid] = a / sc[128];
    }
}

// x[t][:hid] = silu(x[t][:hid]) * x[t][hid:2 hid] written to y[t][:hid]
extern "C" __global__ void mio_swiglu(const float* x, float* y, int T, int hid) {
    long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= (long long)T * hid) return;
    long long t = e / hid, c = e % hid;
    y[e] = mio_silu(x[t * 2 * hid + c]) * x[t * 2 * hid + hid + c];
}

// dst[i] = src[i]
extern "C" __global__ void mio_copy(float* dst, const float* src, int n) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n) dst[e] = src[e];
}

// out[t][tap * C + c] = x[t + tap - 1][c], zero outside
extern "C" __global__ void mio_im2col3(const float* x, float* out, int T, int C) {
    long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= (long long)T * 3 * C) return;
    int t = e / (3 * C), r = e % (3 * C), tap = r / C, c = r % C;
    int s = t + tap - 1;
    out[e] = (s >= 0 && s < T) ? x[(long long)s * C + c] : 0.f;
}

// Group norm over x [t][C] in G groups, then SiLU, in place. grid G, 256 threads. `mode` 0: statistics over all the rows and the
// group's channels; 1: the given fixed ones; 2: running statistics: the fixed ones as a prior of `n0` rows, plus the rows
// [lo, hi) of this call merged into the (count, mean, squared deviations) kept in `st` for each group from the earlier calls.
// In mode 0 the statistics used are left in `st` (count, mean, variance).
extern "C" __global__ void __launch_bounds__(256) mio_gn(float* x, const float* w, const float* b, const float* fmean, const float* fvar, double* st,
        int T, int C, int G, int mode, int lo, int hi, float n0) {
    __shared__ double red[16];
    __shared__ float stat[2];
    int g = blockIdx.x, gs = C / G;
    if (mode == 1) {
        if (threadIdx.x == 0) { stat[0] = fmean[g]; stat[1] = fvar[g]; }
    } else {
        int r0 = mode == 2 ? lo : 0, r1 = mode == 2 ? hi : T;
        int n = (r1 - r0) * gs;
        double s = 0.0;
        for (int e = threadIdx.x; e < n; e += 256) s += x[(long long)(r0 + e / gs) * C + g * gs + e % gs];
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
        __syncthreads();
        double s1 = 0.0;
        for (int i = 0; i < 8; i++) s1 += red[i];
        __syncthreads();
        double m0 = n > 0 ? s1 / n : 0.0, v = 0.0;
        for (int e = threadIdx.x; e < n; e += 256) { double d = x[(long long)(r0 + e / gs) * C + g * gs + e % gs] - m0; v += d * d; }
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if ((threadIdx.x & 31) == 0) red[8 + (threadIdx.x >> 5)] = v;
        __syncthreads();
        if (threadIdx.x == 0) {
            double s2 = 0.0;
            for (int i = 0; i < 8; i++) s2 += red[8 + i];
            if (mode == 0) { stat[0] = (float)(s1 / n); stat[1] = (float)(s2 / n); st[3 * g] = n; st[3 * g + 1] = stat[0]; st[3 * g + 2] = stat[1]; }
            else {
                // centred sums of this call, merged with the earlier calls' (count, mean, squared deviations) and the prior
                double* q = st + 3 * g;
                double na = q[0], ma = q[1], ma2 = q[2], nb = n;
                double nt = na + nb, d = m0 - ma;
                double mt = nt > 0 ? ma + d * nb / nt : 0.0;
                double m2 = ma2 + s2 + d * d * na * nb / (nt > 0 ? nt : 1.0);
                q[0] = nt; q[1] = mt; q[2] = m2;
                double wp = (double)n0 * gs, pm = fmean[g], dp = pm - mt;
                double nn = nt + wp;
                double mean = (wp * pm + nt * mt) / nn;
                double var = (wp * fvar[g] + m2 + wp * nt / nn * dp * dp) / nn;
                stat[0] = (float)mean; stat[1] = (float)var;
            }
        }
    }
    __syncthreads();
    float mean = stat[0], inv = 1.f / sqrtf(stat[1] + 1e-6f);
    int n = T * gs;
    for (int e = threadIdx.x; e < n; e += 256) {
        long long at = (long long)(e / gs) * C + g * gs + e % gs;
        int ch = g * gs + e % gs;
        x[at] = mio_silu((x[at] - mean) * inv * w[ch] + b[ch]);
    }
}

// The five scalar levels of each code, projected to 768 channels: out[t][c] = b[c] + sum_l lv[l] w[c][l].
extern "C" __global__ void mio_content(const unsigned* codes, const float* w, const float* b, float* out, int T, int C) {
    long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= (long long)T * C) return;
    int t = e / C, c = e % C;
    unsigned code = codes[t];
    int lev[5] = {8, 8, 8, 5, 5};
    unsigned basis = 1;
    float acc = b[c];
    for (int l = 0; l < 5; l++) {
        float half = (float)(lev[l] / 2);
        acc += (((float)((code / basis) % lev[l]) - half) / half) * w[c * 5 + l];
        basis *= lev[l];
    }
    out[e] = acc;
}

// head [t][1922] (log magnitude, phase) to re, im [t][961]
extern "C" __global__ void mio_spec(const float* head, float* re, float* im, int T) {
    long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= (long long)T * 961) return;
    long long t = e / 961; int k = e % 961;
    float mag = fminf(expf(head[t * 1922 + k]), 100.f);
    float s, c;
    sincosf(head[t * 1922 + 961 + k], &s, &c);
    re[e] = mag * c;
    im[e] = mag * s;
}

// Output sample i (position i + 720 of the overlap-add) from the frames that cover it, divided by the window envelope.
extern "C" __global__ void __launch_bounds__(256) mio_istft(const float* re, const float* im, const float* tc, const float* ts, const float* win, float* out, int T, int n_out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_out) return;
    int p = i + 720;
    int f_hi = min(T - 1, p / 480);
    int f_lo = p >= 1919 ? (p - 1919 + 479) / 480 : 0;
    float y = 0.f, env = 0.f;
    for (int f = f_lo; f <= f_hi; f++) {
        int n = p - f * 480;
        const float* r = re + (long long)f * 961;
        const float* m = im + (long long)f * 961;
        float acc = r[0] + ((n & 1) ? -r[960] : r[960]);
        float part = 0.f;
        for (int k = 1; k < 960; k++) {
            int idx = (k * n) % 1920;
            part += r[k] * tc[idx] - m[k] * ts[idx];
        }
        acc += 2.f * part;
        y += acc / 1920.f * win[n];
        env += win[n] * win[n];
    }
    out[i] = y / env;
}
"#;
