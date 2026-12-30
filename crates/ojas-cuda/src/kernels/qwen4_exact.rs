//! The hyper-connection reads of `kernels::qwen4` for the many rows of a prompt with the bits of a step's read.
//!
//! The step kernels (`q4_hc_down_<R>`, `q4_hc_up_<R>`) sum their products in f32 in an order the arithmetic fixes: a 16-weight chain
//! (`fmaf` from zero), four such chains a lane scaled and added in order, the 32 lanes' sums by a butterfly. The many-row kernels of
//! `qwen4_prompt` round the normalised streams to 16 bits and use the integer tensor cores, which is a different arithmetic, so a prompt
//! read by them parts from the step's bits in every layer and the choice of experts flips where two scores are close. These kernels
//! make the same sums for many rows: a thread keeps the 16 sums of 4 rows by 4 tokens, goes through the lanes' chains in the order
//! the butterfly adds them (bit-reversed), and folds each chain into a stack of five partial sums as a binary counter does, which is
//! the butterfly's tree. The weights are converted once a block, not once a thread.
//!
//! | entry           | does                                                                                | launch |
//! |-----------------|-------------------------------------------------------------------------------------|--------|
//! | `q4x_xw_bf16`  | f32 rows against bf16 weights (the indexer's and the n-gram layer's products), the steps' sums | `[ceil(M / 64), N / 64]`, 256 |
//! | `q4x_hc_prep`   | the write (`res_out = res + blk * 2 sigmoid(jp / 4)`), the norms' factors             | `[M, 4]`, 256 |
//! | `q4x_hc_down`   | the down products of the normed streams: sums of 2,048 values of a stream per row of the matrix | `[ceil(M / 64), 5, 4]`, 208 |
//! | `q4x_hc_low`    | from the four streams' sums: the low rank's silu and the injection                  | 1-D over M * 260 |
//! | `q4x_hc_up`     | the up products, the gates, the mean of the streams, and the quantiser of `pq_quant2`  | `[64, ceil(M / 32)]`, 256 |
use super::qwen4;

/// The helpers and constants of `qwen4` that these kernels use.
pub fn shared() -> String {
    format!("{}\n{}", qwen4::shared(), super::part(qwen4::BODY, "#define HC_D 2048", "// 16 int8 of a weight row against 16 values"))
}

/// Dynamic shared memory of `q4x_hc_up`: the weights of a stage as floats, their scales, and the values they meet.
pub const UP_BYTES: u32 = 4 * (128 * 36 + 128 * 4 + 32 * 36);

pub const BODY: &str = r#"
// the 32 lanes in the order a binary counter meets them: the bits of j reversed (j = 0, 1, 2 .. is lane 0, 16, 8, 24 ..), so the pairs
// that the butterfly's first step adds (lane, lane ^ 16) are neighbours, then those of the second, and so on
__device__ __forceinline__ int qx_lane(int j) { return (int)(__brev((unsigned)j) >> 27); }

// one partial sum (of the lane j's chain) into the five-deep stack of a sum, as a binary counter carries: the butterfly's tree. Returns the
// sum of all 32 after the last (j = 31).
__device__ __forceinline__ float qx_push(float (&st)[5], float v, int j) {
    bool done = false;
    #pragma unroll
    for (int b = 0; b < 5; b++) {
        if (!done) {
            if ((j >> b) & 1) v = st[b] + v;
            else { st[b] = v; done = true; }
        }
    }
    return v;
}

// The write and the norm factors of the stream blockIdx.y of row blockIdx.x: as `hc_down_body` (one row, one block gives the whole stream).
extern "C" __global__ void __launch_bounds__(256) q4x_hc_prep(const float* res, const float* blk, const float* jp, float* res_out, const float* gamma,
    float* inv_out, unsigned flags, float eps, unsigned m) {
    __shared__ float red[8];
    const int row = blockIdx.x, c = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (row >= (int)m) return;
    float4 a[2], b[2];
    float w = 0.0f;
    #pragma unroll
    for (int j = 0; j < 2; j++) {
        a[j] = ((const float4*)(res + ((long long)row * HC_S + c) * HC_D))[tid + 256 * j];
        b[j] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    if (flags & 1u) {
        #pragma unroll
        for (int j = 0; j < 2; j++) b[j] = ((const float4*)(blk + (long long)row * HC_D))[tid + 256 * j];
        w = 2.0f / (1.0f + expf(-jp[(long long)row * HC_S + c] * 0.25f));
    }
    float ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 2; j++) {
        if (flags & 1u) { a[j].x = a[j].x + b[j].x * w; a[j].y = a[j].y + b[j].y * w; a[j].z = a[j].z + b[j].z * w; a[j].w = a[j].w + b[j].w * w; }
        ((float4*)(res_out + ((long long)row * HC_S + c) * HC_D))[tid + 256 * j] = a[j];
        ss += a[j].x * a[j].x + a[j].y * a[j].y + a[j].z * a[j].z + a[j].w * a[j].w;
    }
    ss = warp_all_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float t = red[0];
        #pragma unroll
        for (int i = 1; i < 8; i++) t += red[i];
        inv_out[(long long)row * HC_S + c] = rsqrtf(t / (float)HC_D + eps);
    }
}

#define QX_TOK 64
#define QX_ROWS 52
#define QX_LD 68

// `y[m][n] = x[m] . w[n]` for rows of 2,048 f32 values and bf16 weights, the sums as the steps' (`q4a_idx`, `q4r_gemv_bf16`) make them: a lane's chain
// over its eight chunks of eight values (chunk lane + 32 j), the 32 lanes by the butterfly. 64 tokens by 64 rows a block, 4 by 4 a thread.
extern "C" __global__ void __launch_bounds__(256) q4x_xw_bf16(const float* __restrict__ x, const unsigned short* __restrict__ w, float* y, unsigned n, unsigned m) {
    __shared__ __align__(16) float xs[64][QX_LD];
    __shared__ __align__(16) float ws[64][QX_LD];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4, row0 = blockIdx.x * 64, n0 = blockIdx.y * 64;
    float st[4][4][5], acc[4][4];
    #pragma unroll
    for (int t = 0; t < 4; t++)
        #pragma unroll
        for (int r = 0; r < 4; r++) acc[t][r] = 0.f;
    #pragma unroll 1
    for (int j = 0; j < 32; j++) {
        const int l = qx_lane(j);
        __syncthreads();
        #pragma unroll
        for (int h = 0; h < 4; h++) {
            const int q = tid + 256 * h, t = q >> 4, jj = (q >> 1) & 7, e = q & 1, row = row0 + t;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (row < (int)m) v = *(const float4*)(x + (long long)row * 2048 + 8 * (l + 32 * jj) + 4 * e);
            *(float4*)&xs[t][jj * 8 + 4 * e] = v;
        }
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const int q = tid + 256 * h, r = q >> 3, jj = q & 7;
            const uint4 u = __ldg((const uint4*)(w + (long long)(n0 + r) * 2048) + (l + 32 * jj));
            *(float4*)&ws[r][jj * 8] = make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u), __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u));
            *(float4*)&ws[r][jj * 8 + 4] = make_float4(__uint_as_float(u.z << 16), __uint_as_float(u.z & 0xffff0000u), __uint_as_float(u.w << 16), __uint_as_float(u.w & 0xffff0000u));
        }
        __syncthreads();
        float s[4][4];
        #pragma unroll
        for (int t = 0; t < 4; t++)
            #pragma unroll
            for (int r = 0; r < 4; r++) s[t][r] = 0.f;
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 4) {
            float4 xv[4], wv[4];
            #pragma unroll
            for (int t = 0; t < 4; t++) xv[t] = *(const float4*)&xs[ty * 4 + t][kk];
            #pragma unroll
            for (int r = 0; r < 4; r++) wv[r] = *(const float4*)&ws[tx * 4 + r][kk];
            #pragma unroll
            for (int t = 0; t < 4; t++)
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    s[t][r] = fmaf(wv[r].x, xv[t].x, s[t][r]);
                    s[t][r] = fmaf(wv[r].y, xv[t].y, s[t][r]);
                    s[t][r] = fmaf(wv[r].z, xv[t].z, s[t][r]);
                    s[t][r] = fmaf(wv[r].w, xv[t].w, s[t][r]);
                }
        }
        #pragma unroll
        for (int t = 0; t < 4; t++)
            #pragma unroll
            for (int r = 0; r < 4; r++) acc[t][r] = qx_push(st[t][r], s[t][r], j);
    }
    #pragma unroll
    for (int t = 0; t < 4; t++) {
        const int row = row0 + ty * 4 + t;
        if (row < (int)m) *(float4*)(y + (long long)row * n + n0 + tx * 4) = make_float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
    }
}

// 64 tokens by 52 rows of the down matrix for stream blockIdx.z. A thread: 4 tokens (threadIdx.x / 13 * 4 ..) by 4 rows (threadIdx.x % 13 * 4 ..).
// A stage is the chains of one lane (j): four chunks of 16 values at chunk numbers lane, lane + 32, +64, +96.
extern "C" __global__ void __launch_bounds__(208) q4x_hc_down(const float* res, const float* gamma, const signed char* nib, const unsigned char* hdr,
    const float* inv, float* pz, unsigned n, unsigned m) {
    __shared__ __align__(16) float xs[QX_TOK][QX_LD];
    __shared__ __align__(16) float ws[QX_ROWS][QX_LD];
    __shared__ float sd[QX_ROWS][4];
    const int tid = threadIdx.x, c = blockIdx.z, tx = tid % 13, ty = tid / 13;
    const int row0 = blockIdx.x * QX_TOK, wr0 = blockIdx.y * QX_ROWS;
    float st[4][4][5], acc[4][4];
    #pragma unroll
    for (int t = 0; t < 4; t++)
        #pragma unroll
        for (int r = 0; r < 4; r++) acc[t][r] = 0.f;
    #pragma unroll 1
    for (int j = 0; j < 32; j++) {
        const int l = qx_lane(j);
        __syncthreads();
        // the normed values of the stage: 64 tokens x 4 chunks x 16 (float4 a thread: 1,024 in all)
        for (int q = tid; q < QX_TOK * 16; q += 208) {
            const int t = q >> 4, i = (q >> 2) & 3, e = q & 3, row = row0 + t;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (row < (int)m) {
                const int k = (32 * i + l) * 16 + 4 * e;
                const float4 a = *(const float4*)(res + ((long long)row * HC_S + c) * HC_D + k), g = *(const float4*)(gamma + c * HC_D + k);
                const float iv = inv[(long long)row * HC_S + c];
                v = make_float4(a.x * iv * g.x, a.y * iv * g.y, a.z * iv * g.z, a.w * iv * g.w);
            }
            *(float4*)&xs[t][i * 16 + 4 * e] = v;
        }
        // the weights: a chunk of one row a thread
        {
            const int r = tid >> 2, i = tid & 3, wr = wr0 + r, cc = 32 * i + l;
            float4 f[4];
            #pragma unroll
            for (int u = 0; u < 4; u++) f[u] = make_float4(0.f, 0.f, 0.f, 0.f);
            float d = 0.f;
            if (wr < (int)n) {
                const uint4 q = __ldg((const uint4*)(nib + (long long)wr * HC_K + c * HC_D) + cc);
                const unsigned w4[4] = {q.x, q.y, q.z, q.w};
                #pragma unroll
                for (int u = 0; u < 4; u++) f[u] = make_float4(hc_b(w4[u], 0), hc_b(w4[u], 1), hc_b(w4[u], 2), hc_b(w4[u], 3));
                d = hc_h2f(__ldg((const unsigned short*)hdr + (long long)wr * (HC_K / 32) + c * (HC_D / 32) + (cc >> 1)));
            }
            #pragma unroll
            for (int u = 0; u < 4; u++) *(float4*)&ws[r][i * 16 + 4 * u] = f[u];
            sd[r][i] = d;
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            float s[4][4];
            #pragma unroll
            for (int t = 0; t < 4; t++)
                #pragma unroll
                for (int r = 0; r < 4; r++) s[t][r] = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < 16; kk += 4) {
                float4 x[4], w[4];
                #pragma unroll
                for (int t = 0; t < 4; t++) x[t] = *(const float4*)&xs[ty * 4 + t][i * 16 + kk];
                #pragma unroll
                for (int r = 0; r < 4; r++) w[r] = *(const float4*)&ws[tx * 4 + r][i * 16 + kk];
                #pragma unroll
                for (int t = 0; t < 4; t++)
                    #pragma unroll
                    for (int r = 0; r < 4; r++) {
                        s[t][r] = fmaf(w[r].x, x[t].x, s[t][r]);
                        s[t][r] = fmaf(w[r].y, x[t].y, s[t][r]);
                        s[t][r] = fmaf(w[r].z, x[t].z, s[t][r]);
                        s[t][r] = fmaf(w[r].w, x[t].w, s[t][r]);
                    }
            }
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                const float d = sd[tx * 4 + r][i];
                #pragma unroll
                for (int t = 0; t < 4; t++) acc[t][r] += d * s[t][r];
            }
        }
        #pragma unroll
        for (int t = 0; t < 4; t++)
            #pragma unroll
            for (int r = 0; r < 4; r++) { acc[t][r] = qx_push(st[t][r], acc[t][r], j); if (j < 31) acc[t][r] = 0.f; }
    }
    #pragma unroll
    for (int t = 0; t < 4; t++) {
        const int row = row0 + ty * 4 + t;
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            const int wr = wr0 + tx * 4 + r;
            if (row < (int)m && wr < (int)n) pz[((long long)row * 264 + wr) * HC_S + c] = acc[t][r];
        }
    }
}

// The low rank's values (silu of the mean of the four streams' sums) and the injection of the next write, of row blockIdx.x * 256 ...
extern "C" __global__ void q4x_hc_low(const float* pz, float* low, float* inj, unsigned n, unsigned m) {
    const long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned row = (unsigned)(q / 260), k = (unsigned)(q % 260);
    if (row >= m || k >= n) return;
    const float4 p = *(const float4*)(pz + ((long long)row * 264 + k) * HC_S);
    if (k < HC_RANK) low[(long long)row * HC_RANK + k] = hc_silu((((p.x + p.y) + p.z) + p.w) * 0.25f);
    else inj[(long long)row * HC_S + (k - HC_RANK)] = ((p.x + p.y) + p.z) + p.w;
}

// 32 tokens (a warp 4 of them) by the 4 streams' rows of the up matrix for 32 values of `mixed` (a lane one value). A stage is four lanes' chains of eight.
extern "C" __global__ void __launch_bounds__(256) q4x_hc_up(const float* res, const float* gamma, const float* inv, const float* low,
    const signed char* nib, const unsigned char* hdr, float* mixed, signed char* qhi, signed char* qlo, float2* meta, unsigned flags, unsigned m) {
    extern __shared__ __align__(16) float up_dyn[];
    float (*wf)[36] = (float (*)[36])up_dyn;                  // [128 rows][4 lanes x 8 values]
    float (*sc)[4] = (float (*)[4])(up_dyn + 128 * 36);       // [128][4]
    float (*xv)[36] = (float (*)[36])(up_dyn + 128 * 36 + 128 * 4);     // [32 tokens][4 lanes x 8]
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, i0 = blockIdx.x * 32, row0 = blockIdx.y * 32;
    float st[4][4][5], acc[4][4];
    #pragma unroll
    for (int t = 0; t < 4; t++)
        #pragma unroll
        for (int c = 0; c < 4; c++) acc[t][c] = 0.f;
    #pragma unroll 1
    for (int jb = 0; jb < 8; jb++) {
        __syncthreads();
        // the weights: row r = c * 32 + i of the tile, four lanes of eight values: two (row, lane) a thread
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const int q = tid + 256 * h, r = q >> 2, ls = q & 3, l = qx_lane(4 * jb + ls), ur = (r >> 5) * HC_D + i0 + (r & 31);
            const uint2 w = __ldg((const uint2*)(nib + (long long)ur * HC_RANK) + l);
            const unsigned w2[2] = {w.x, w.y};
            #pragma unroll
            for (int u = 0; u < 2; u++) *(float4*)&wf[r][ls * 8 + 4 * u] = make_float4(hc_b(w2[u], 0), hc_b(w2[u], 1), hc_b(w2[u], 2), hc_b(w2[u], 3));
            sc[r][ls] = hc_h2f(__ldg((const unsigned short*)hdr + (long long)ur * (HC_RANK / 32) + (l >> 2)));
        }
        // the values: 32 tokens x 4 lanes x 8 (float4: 256)
        {
            const int t = tid >> 3, ls = (tid >> 1) & 3, e = tid & 1, row = row0 + t, l = qx_lane(4 * jb + ls);
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (row < (int)m) v = *(const float4*)(low + (long long)row * HC_RANK + 8 * l + 4 * e);
            *(float4*)&xv[t][ls * 8 + 4 * e] = v;
        }
        __syncthreads();
        #pragma unroll
        for (int ls = 0; ls < 4; ls++) {
            float s[4][4];
            float4 x0[4], x1[4];
            #pragma unroll
            for (int t = 0; t < 4; t++) { x0[t] = *(const float4*)&xv[warp * 4 + t][ls * 8]; x1[t] = *(const float4*)&xv[warp * 4 + t][ls * 8 + 4]; }
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                const float4 w0 = *(const float4*)&wf[c * 32 + lane][ls * 8], w1 = *(const float4*)&wf[c * 32 + lane][ls * 8 + 4];
                const float d = sc[c * 32 + lane][ls];
                #pragma unroll
                for (int t = 0; t < 4; t++) {
                    float a = w0.x * x0[t].x;
                    a = fmaf(w0.y, x0[t].y, a);
                    a = fmaf(w0.z, x0[t].z, a);
                    a = fmaf(w0.w, x0[t].w, a);
                    a = fmaf(w1.x, x1[t].x, a);
                    a = fmaf(w1.y, x1[t].y, a);
                    a = fmaf(w1.z, x1[t].z, a);
                    a = fmaf(w1.w, x1[t].w, a);
                    s[t][c] = __fmul_rn(d, a);       // rounded here: the step adds it as a shuffled value, which no fma can take
                }
            }
            #pragma unroll
            for (int t = 0; t < 4; t++)
                #pragma unroll
                for (int c = 0; c < 4; c++) { acc[t][c] = qx_push(st[t][c], s[t][c], 4 * jb + ls); }
        }
    }
    #pragma unroll
    for (int t = 0; t < 4; t++) {
        const int row = row0 + warp * 4 + t;
        if (row >= (int)m) continue;
        float out = 0.0f;
        #pragma unroll
        for (int c = 0; c < HC_S; c++) {
            const float xr = res[((long long)row * HC_S + c) * HC_D + i0 + lane], gm = gamma[c * HC_D + i0 + lane], iv = inv[(long long)row * HC_S + c];
            out += (xr * iv * gm) * (1.0f / (1.0f + expf(-acc[t][c])));
        }
        out *= 0.25f;
        mixed[(long long)row * HC_D + i0 + lane] = out;
        if (!(flags & 1u)) continue;
        float mx = fabsf(out);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        const float f = mx > 0.f ? 32512.f / mx : 0.f, s = mx / 32512.f;
        const int q = __float2int_rn(out * f), h = (q + 128) >> 8;
        int sum = q;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const long long b = (long long)row * (HC_D / 32) + blockIdx.x;
        qhi[b * 32 + lane] = (signed char)h;
        qlo[b * 32 + lane] = (signed char)(q - (h << 8));
        if (lane == 0) pq_put_factors(meta, b, s, s * (float)sum);
    }
}
"#;

pub const NAMES: &[&str] = &["q4x_xw_bf16", "q4x_hc_prep", "q4x_hc_down", "q4x_hc_low", "q4x_hc_up"];
