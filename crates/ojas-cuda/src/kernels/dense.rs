//! Kernels of the generic dense decoder (`dense_k.rs`): an f32 residual stream of `M` rows,
//! activations handed to the matmuls as f32 (tensor-core GEMM) and f16 (one-row GEMV) alike.
//!
//! Every row has its own position, read from an int array: a decode step points it into its
//! two-int control buffer (`[token, position]`), a prompt chunk into an array it uploaded, so one
//! kernel serves the recorded single-token step and the batched prefill.
//!
//! Attention walks the keys of a row in tiles of 128, keeping a running maximum and sum, so
//! any context length and head size up to 256 work with a fixed amount of shared memory. The
//! rotation takes its frequency table from the host (`ojas_arch::rope`), which is how scaled and
//! factor-carrying files reach it, and pairs `(i, i + n/2)` or `(2i, 2i + 1)` as told.
pub const BODY: &str = r#"
// ---- embedding rows ------------------------------------------------------------------------
extern "C" __global__ void dk_embed_f16(const __half* t, const int* ids, float* x, int d, float scale, int M) {
    int m = blockIdx.x; if (m >= M) return;
    const __half* row = t + (size_t)ids[m] * d;
    for (int i = threadIdx.x; i < d; i += blockDim.x) x[(size_t)m * d + i] = __half2float(row[i]) * scale;
}
extern "C" __global__ void dk_embed_q8(const unsigned char* t, const int* ids, float* x, int d, float scale, int M) {
    int m = blockIdx.x; if (m >= M) return;
    const unsigned char* row = t + (size_t)ids[m] * (d / 32) * 34;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        const unsigned char* b = row + (i >> 5) * 34;
        float dh = __half2float(*(const __half*)b);
        x[(size_t)m * d + i] = dh * (float)(signed char)b[2 + (i & 31)] * scale;
    }
}
// block { u8 ql[128]; u8 qh[64]; i8 scales[16]; half d; } = 210 bytes / 256 weights
extern "C" __global__ void dk_embed_q6k(const unsigned char* t, const int* ids, float* x, int d, float scale, int M) {
    int m = blockIdx.x; if (m >= M) return;
    const unsigned char* row = t + (size_t)ids[m] * (d / 256) * 210;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        const unsigned char* b = row + (i >> 8) * 210;
        int j = i & 255, n = j >> 7, r = j & 127, l = r & 31, g = r >> 5;
        const unsigned char* ql = b + 64 * n;
        const unsigned char* qh = b + 128 + 32 * n;
        const signed char* sc = (const signed char*)(b + 192) + 8 * n;
        int lo = (g & 1) ? ql[l + 32] : ql[l];
        int nib = (g < 2) ? (lo & 15) : (lo >> 4);
        int q = (nib | (((qh[l] >> (2 * g)) & 3) << 4)) - 32;
        float dh = __half2float(*(const __half*)(b + 208));
        x[(size_t)m * d + i] = dh * (float)sc[(l >> 4) + 2 * g] * (float)q * scale;
    }
}

// ---- norms ---------------------------------------------------------------------------------
__device__ __forceinline__ float dk_bsum(float v, float* red) {
    v = warp_all_sum(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = 0.f;
    for (int w = 0; w < (int)(blockDim.x >> 5); w++) r += red[w];
    return r;
}
// y = x * rsqrt(mean(x^2) + eps) * w, f32 and f16 copies; one block a row
extern "C" __global__ void dk_rmsnorm(const float* x, const float* w, float* y, __half* yh, int d, float eps) {
    __shared__ float red[32];
    const float* xr = x + (size_t)blockIdx.x * d;
    float ss = 0.f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) ss += xr[i] * xr[i];
    ss = dk_bsum(ss, red);
    float inv = 1.0f / sqrtf(ss / (float)d + eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float v = xr[i] * inv * w[i];
        y[(size_t)blockIdx.x * d + i] = v;
        yh[(size_t)blockIdx.x * d + i] = __float2half(v);
    }
}
// x += rmsnorm(y) * w: a sandwich norm closing a branch before its residual add
extern "C" __global__ void dk_norm_add(const float* y, const float* w, float* x, int d, float eps) {
    __shared__ float red[32];
    const float* yr = y + (size_t)blockIdx.x * d;
    float ss = 0.f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) ss += yr[i] * yr[i];
    ss = dk_bsum(ss, red);
    float inv = 1.0f / sqrtf(ss / (float)d + eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x) x[(size_t)blockIdx.x * d + i] += yr[i] * inv * w[i];
}
// per-head norm of q or k rows in place: grid (heads, rows)
extern "C" __global__ void dk_headnorm(float* v, const float* w, int hd, int row_stride, float eps) {
    __shared__ float red[32];
    float* p = v + (size_t)blockIdx.y * row_stride + (size_t)blockIdx.x * hd;
    float ss = 0.f;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) ss += p[i] * p[i];
    ss = dk_bsum(ss, red);
    float inv = 1.0f / sqrtf(ss / (float)hd + eps);
    for (int i = threadIdx.x; i < hd; i += blockDim.x) p[i] = p[i] * inv * w[i];
}
extern "C" __global__ void dk_to_half(const float* x, __half* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}

// ---- rotary embedding ----------------------------------------------------------------------
// grid (heads, rows); `n_rot/2` threads a head. neox: pairs (i, i + n_rot/2), else (2i, 2i + 1).
extern "C" __global__ void dk_rope(float* v, const float* inv_freq, const int* pos, int hd, int n_rot,
                                   int row_stride, int neox, float mscale) {
    int i = threadIdx.x; int half_ = n_rot / 2;
    if (i >= half_) return;
    float* p = v + (size_t)blockIdx.y * row_stride + (size_t)blockIdx.x * hd;
    float ang = (float)pos[blockIdx.y] * inv_freq[i];
    float s = sinf(ang) * mscale, c = cosf(ang) * mscale;
    int a = neox ? i : 2 * i, b = neox ? i + half_ : 2 * i + 1;
    float x0 = p[a], x1 = p[b];
    p[a] = x0 * c - x1 * s;
    p[b] = x0 * s + x1 * c;
}
// q and k of a row in one launch: grid (nh + nkv, rows), `n_rot/2` threads a head
extern "C" __global__ void dk_rope2(float* q, float* k, const float* inv_freq, const int* pos, int hd, int n_rot,
                                    int qstride, int kstride, int nh, int neox, float mscale) {
    int i = threadIdx.x; int half_ = n_rot / 2;
    if (i >= half_) return;
    float* p = (int)blockIdx.x < nh ? q + (size_t)blockIdx.y * qstride + (size_t)blockIdx.x * hd
                                    : k + (size_t)blockIdx.y * kstride + (size_t)(blockIdx.x - nh) * hd;
    float ang = (float)pos[blockIdx.y] * inv_freq[i];
    float s = sinf(ang) * mscale, c = cosf(ang) * mscale;
    int a = neox ? i : 2 * i, b = neox ? i + half_ : 2 * i + 1;
    float x0 = p[a], x1 = p[b];
    p[a] = x0 * c - x1 * s;
    p[b] = x0 * s + x1 * c;
}
// rows of src (stride `stride`) scattered into columns [off, off + n) of rows of width `ntot`
extern "C" __global__ void dk_cols(const float* src, float* dst, int n, int ntot, int off, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) dst[(size_t)(i / n) * ntot + off + i % n] = src[i];
}
// the row's keys and values into the f16 cache at its position
extern "C" __global__ void dk_kv_store(const float* k, const float* v, __half* kc, __half* vc,
                                       const int* pos, const int* slot, int kvdim, int sstride, int cstride) {
    size_t at = (size_t)slot[blockIdx.x] * cstride + (size_t)pos[blockIdx.x] * kvdim;
    for (int i = threadIdx.x; i < kvdim; i += blockDim.x) {
        kc[at + i] = __float2half(k[(size_t)blockIdx.x * sstride + i]);
        vc[at + i] = __float2half(v[(size_t)blockIdx.x * sstride + i]);
    }
}

// ---- attention -----------------------------------------------------------------------------
// One block of 128 threads per (head, row, key split). Keys are scored 128 at a time, a thread a
// key; the values are summed by thread groups that each own a pair of head dimensions and every
// G-th key. A row's keys are cut into `nsplit` runs, one block each: with one split the block
// writes the answer, with more it writes an unnormalised partial (accumulator, maximum, sum) for
// `dk_attn_merge`. `window` > 0: only the last `window` keys (self included) are seen.
// `softcap` > 0: scores go through cap * tanh(score / cap). Head size at most 256 and even.
extern "C" __global__ void __launch_bounds__(128) dk_attn(
    const float* q, const __half* kc0, const __half* vc0, float* out, __half* outh, const int* pos, const int* slot,
    float* part, int cstride, int hd, int kvdim, int group, float scale, int window, float softcap, int qstride,
    int ostride, int nsplit) {
    __shared__ float qs[256];
    __shared__ float ps[128];
    __shared__ float red[32];
    __shared__ float sacc[256];
    const int h = blockIdx.x, m = blockIdx.y, z = blockIdx.z, t = threadIdx.x;
    const int kvh = h / group;
    const int p = pos[m];
    const __half* kc = kc0 + (size_t)slot[m] * cstride;
    const __half* vc = vc0 + (size_t)slot[m] * cstride;
    const int lo = (window > 0 && p - window + 1 > 0) ? p - window + 1 : 0;
    const int per = (p - lo + 1 + nsplit - 1) / nsplit;
    const int start = lo + z * per;
    const int jend = min(p + 1, start + per);
    for (int i = t; i < hd; i += 128) qs[i] = q[(size_t)m * qstride + (size_t)h * hd + i] * scale;
    __syncthreads();
    const int hp = hd / 2;
    const int G = 128 / hp;
    const int g = t / hp, dp = t % hp;
    float ax = 0.f, ay = 0.f, mrun = -1e30f, lsum = 0.f;
    for (int j0 = start; j0 < jend; j0 += 128) {
        int j = j0 + t;
        float s = -1e30f;
        if (j < jend) {
            const __half2* kr = (const __half2*)(kc + (size_t)j * kvdim + (size_t)kvh * hd);
            float a = 0.f;
            #pragma unroll 4
            for (int i = 0; i < hp; i++) {
                float2 kk = __half22float2(kr[i]);
                a += qs[2 * i] * kk.x + qs[2 * i + 1] * kk.y;
            }
            if (softcap > 0.f) a = softcap * tanhf(a / softcap);
            s = a;
        }
        // tile maximum
        float tm = s;
        for (int o = 16; o > 0; o >>= 1) tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, o));
        __syncthreads();
        if ((t & 31) == 0) red[t >> 5] = tm;
        __syncthreads();
        tm = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
        float mnew = fmaxf(mrun, tm);
        float corr = expf(mrun - mnew);
        float pj = (j < jend) ? expf(s - mnew) : 0.f;
        ps[t] = pj;
        lsum = lsum * corr + dk_bsum(pj, red);
        ax *= corr; ay *= corr;
        __syncthreads();
        int nk = min(128, jend - j0);
        if (g < G) {
            for (int kk = g; kk < nk; kk += G) {
                float pw = ps[kk];
                float2 vv = __half22float2(((const __half2*)(vc + (size_t)(j0 + kk) * kvdim + (size_t)kvh * hd))[dp]);
                ax += pw * vv.x; ay += pw * vv.y;
            }
        }
        mrun = mnew;
        __syncthreads();
    }
    if (g < G) { sacc[2 * (g * hp + dp)] = ax; sacc[2 * (g * hp + dp) + 1] = ay; }
    __syncthreads();
    if (t < hp) {
        float sx = 0.f, sy = 0.f;
        for (int gg = 0; gg < G; gg++) { sx += sacc[2 * (gg * hp + t)]; sy += sacc[2 * (gg * hp + t) + 1]; }
        if (nsplit == 1) {
            float r = 1.0f / lsum;
            size_t o = (size_t)m * ostride + (size_t)h * hd + 2 * t;
            out[o] = sx * r; out[o + 1] = sy * r;
            outh[o] = __float2half(sx * r); outh[o + 1] = __float2half(sy * r);
        } else {
            float* pp = part + (((size_t)m * gridDim.x + h) * nsplit + z) * (hd + 2);
            pp[2 * t] = sx; pp[2 * t + 1] = sy;
            if (t == 0) { pp[hd] = mrun; pp[hd + 1] = lsum; }
        }
    }
}
// ---- the row after its fused q|k|v product ------------------------------------------------
// Bias, the per-head norms of q and k, the rotation of q and k and the keys and values into the f16
// cache in one launch: grid (nh + 2 * nkv, rows), 128 threads. The same arithmetic, in the same order, as
// `dk_bias`, `dk_headnorm`, `dk_rope2` and `dk_kv_store` run one after the other.
extern "C" __global__ void __launch_bounds__(128) dk_qkv_post(
    float* qkv, const float* bias, const float* qn, const float* kn, const float* inv_freq, const int* pos,
    const int* slot, __half* kc, __half* vc, int hd, int nh, int nkv, int n_rot, int neox, float mscale,
    float eps, int qkvd, int cstride, int norm, int has_bias) {
    __shared__ float red[32];
    const int h = blockIdx.x, m = blockIdx.y, t = threadIdx.x;
    const int kvdim = nkv * hd;
    float* p = qkv + (size_t)m * qkvd + (size_t)h * hd;
    if (has_bias) {
        for (int i = t; i < hd; i += 128) p[i] += bias[(size_t)h * hd + i];
        __syncthreads();
    }
    const bool isq = h < nh, isk = !isq && h < nh + nkv;
    if (isq || isk) {
        if (norm) {
            const float* w = isq ? qn : kn;
            float ss = 0.f;
            for (int i = t; i < hd; i += 128) ss += p[i] * p[i];
            ss = dk_bsum(ss, red);
            float inv = 1.0f / sqrtf(ss / (float)hd + eps);
            for (int i = t; i < hd; i += 128) p[i] = p[i] * inv * w[i];
            __syncthreads();
        }
        const int half_ = n_rot / 2;
        if (t < half_) {
            float ang = (float)pos[m] * inv_freq[t];
            float s = sinf(ang) * mscale, c = cosf(ang) * mscale;
            int a = neox ? t : 2 * t, b = neox ? t + half_ : 2 * t + 1;
            float x0 = p[a], x1 = p[b];
            p[a] = x0 * c - x1 * s;
            p[b] = x0 * s + x1 * c;
        }
        __syncthreads();
    }
    if (!isq) {
        const int kvh = isk ? h - nh : h - nh - nkv;
        __half* c = isk ? kc : vc;
        size_t at = (size_t)slot[m] * cstride + (size_t)pos[m] * kvdim + (size_t)kvh * hd;
        for (int i = t; i < hd; i += 128) c[at + i] = __float2half(p[i]);
    }
}

// ---- attention of a whole group of query heads ----------------------------------------------
// As `dk_attn`, but a block takes the `group` (<= 8) query heads that share a key/value head: keys and values
// are read once for all of them, keys in 16-byte loads. Per head the arithmetic and its order are those of `dk_attn`
// (scores a key to a thread, values by thread groups that each own a pair of head dimensions).
// grid (kv heads, rows, nsplit); head size a multiple of 8 and at most 256.
extern "C" __global__ void __launch_bounds__(128) dk_attn_g(
    const float* q, const __half* kc0, const __half* vc0, float* out, __half* outh, const int* pos, const int* slot,
    float* part, int cstride, int hd, int kvdim, int group, float scale, int window, float softcap, int qstride,
    int ostride, int nsplit, int nh) {
    __shared__ float qs[8][256];
    __shared__ float ps[8][128];
    __shared__ float red[8][4];
    __shared__ float red2[8][4];
    __shared__ float sacc[8][256];
    const int kvh = blockIdx.x, m = blockIdx.y, z = blockIdx.z, t = threadIdx.x;
    const int G = group;
    const int p = pos[m];
    const __half* kc = kc0 + (size_t)slot[m] * cstride;
    const __half* vc = vc0 + (size_t)slot[m] * cstride;
    const int lo = (window > 0 && p - window + 1 > 0) ? p - window + 1 : 0;
    const int per = (p - lo + 1 + nsplit - 1) / nsplit;
    const int start = lo + z * per;
    const int jend = min(p + 1, start + per);
    for (int g = 0; g < G; g++)
        for (int i = t; i < hd; i += 128) qs[g][i] = q[(size_t)m * qstride + (size_t)(kvh * G + g) * hd + i] * scale;
    __syncthreads();
    const int hp = hd / 2;
    const int KG = 128 / hp;
    const int kg = t / hp, dp = t % hp;
    float ax[8], ay[8], mrun[8], lsum[8];
    #pragma unroll
    for (int g = 0; g < 8; g++) { ax[g] = 0.f; ay[g] = 0.f; mrun[g] = -1e30f; lsum[g] = 0.f; }
    for (int j0 = start; j0 < jend; j0 += 128) {
        const int j = j0 + t;
        float s[8];
        #pragma unroll
        for (int g = 0; g < 8; g++) s[g] = -1e30f;
        if (j < jend) {
            const uint4* kr = (const uint4*)(kc + (size_t)j * kvdim + (size_t)kvh * hd);
            float a[8];
            #pragma unroll
            for (int g = 0; g < 8; g++) a[g] = 0.f;
            for (int c = 0; c < hd / 8; c++) {
                uint4 u = kr[c];
                const __half2* hh = (const __half2*)&u;
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    float2 kk = __half22float2(hh[e]);
                    const int i = 4 * c + e;
                    #pragma unroll
                    for (int g = 0; g < 8; g++)
                        if (g < G) a[g] += qs[g][2 * i] * kk.x + qs[g][2 * i + 1] * kk.y;
                }
            }
            #pragma unroll
            for (int g = 0; g < 8; g++) {
                float v = a[g];
                if (softcap > 0.f) v = softcap * tanhf(v / softcap);
                s[g] = v;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            if (g < G) {
                float tm = s[g];
                for (int o = 16; o > 0; o >>= 1) tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, o));
                if ((t & 31) == 0) red[g][t >> 5] = tm;
            }
        }
        __syncthreads();
        float corr[8];
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            corr[g] = 1.f;
            if (g < G) {
                float tm = fmaxf(fmaxf(red[g][0], red[g][1]), fmaxf(red[g][2], red[g][3]));
                float mnew = fmaxf(mrun[g], tm);
                corr[g] = expf(mrun[g] - mnew);
                float pj = (j < jend) ? expf(s[g] - mnew) : 0.f;
                ps[g][t] = pj;
                float wsum = warp_all_sum(pj);
                if ((t & 31) == 0) red2[g][t >> 5] = wsum;
                mrun[g] = mnew;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            if (g < G) {
                float r = 0.f;
                for (int w = 0; w < 4; w++) r += red2[g][w];
                lsum[g] = lsum[g] * corr[g] + r;
                ax[g] *= corr[g]; ay[g] *= corr[g];
            }
        }
        const int nk = min(128, jend - j0);
        if (kg < KG) {
            for (int kk = kg; kk < nk; kk += KG) {
                float2 vv = __half22float2(((const __half2*)(vc + (size_t)(j0 + kk) * kvdim + (size_t)kvh * hd))[dp]);
                #pragma unroll
                for (int g = 0; g < 8; g++) {
                    if (g < G) {
                        float pw = ps[g][kk];
                        ax[g] += pw * vv.x; ay[g] += pw * vv.y;
                    }
                }
            }
        }
        __syncthreads();
    }
    if (kg < KG) {
        #pragma unroll
        for (int g = 0; g < 8; g++)
            if (g < G) { sacc[g][2 * (kg * hp + dp)] = ax[g]; sacc[g][2 * (kg * hp + dp) + 1] = ay[g]; }
    }
    __syncthreads();
    if (t < hp) {
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            if (g < G) {
                float sx = 0.f, sy = 0.f;
                for (int gg = 0; gg < KG; gg++) { sx += sacc[g][2 * (gg * hp + t)]; sy += sacc[g][2 * (gg * hp + t) + 1]; }
                const int h = kvh * G + g;
                if (nsplit == 1) {
                    float r = 1.0f / lsum[g];
                    size_t o = (size_t)m * ostride + (size_t)h * hd + 2 * t;
                    out[o] = sx * r; out[o + 1] = sy * r;
                    outh[o] = __float2half(sx * r); outh[o + 1] = __float2half(sy * r);
                } else {
                    float* pp = part + (((size_t)m * nh + h) * nsplit + z) * (hd + 2);
                    pp[2 * t] = sx; pp[2 * t + 1] = sy;
                    if (t == 0) { pp[hd] = mrun[g]; pp[hd + 1] = lsum[g]; }
                }
            }
        }
    }
}

// ---- prompt attention on the f16 tensor cores -----------------------------------------------
// The rows of a chunk are one sequence at consecutive positions `pos[0] + i` of slot `slot[0]` (the host
// says so by choosing this kernel). A block takes one query head and 32 rows, a warp sixteen of them, keys 32 at a
// time: scores and the weighted values go through `mma.m16n8k16` with f32 sums. Queries and weights are
// rounded to f16 (the cache is f16 already), so the numbers differ in the last digits from `dk_attn`. Keys before the
// window and after a row's position are masked. grid (ceil(rows / 32), heads), 64 threads.
#define DF_NEG (-1e30f)
__device__ __forceinline__ void df_mma(float* d, const unsigned* a, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned df_pack(float2 v) { const __half2 h = __float22half2_rn(v); return *(const unsigned*)&h; }
template <int HD>
__device__ __forceinline__ void dk_flash_body(const float* q, const __half* kc0, const __half* vc0, float* out, __half* outh,
    const int* pos, const int* slot, int cstride, int kvdim, int group, float scale, int window, int qstride, int ostride, int M) {
    constexpr int ROW = HD / 2 + 4;           // words a key in shared memory: HD halves and 16 bytes of padding
    constexpr int KS = HD / 16, NT = HD / 8;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, j2 = 2 * (lane & 3);
    const int h = blockIdx.y, r0 = blockIdx.x * 32 + warp * 16;
    __shared__ __align__(16) unsigned sm[32 * ROW];
    const int base = pos[0];
    const __half* kc = kc0 + (size_t)slot[0] * cstride;
    const __half* vc = vc0 + (size_t)slot[0] * cstride;
    const int kv = (h / group) * HD;
    const int blast = min(blockIdx.x * 32 + 32, M) - 1;            // last row of the block
    const int keys = base + blast + 1;
    int kfirst = 0;
    if (window > 0) { kfirst = base + blockIdx.x * 32 - window + 1; kfirst = kfirst > 0 ? (kfirst & ~31) : 0; }
    const int rows[2] = {r0 + g, r0 + g + 8};
    unsigned qa[KS][4];
    #pragma unroll
    for (int s = 0; s < KS; s++)
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const int m = rows[i & 1];
            qa[s][i] = m < M ? df_pack(*(const float2*)(q + (size_t)m * qstride + (size_t)h * HD + 16 * s + 8 * (i >> 1) + j2)) : 0u;
        }
    float o[NT][4], mrun[2] = {DF_NEG, DF_NEG}, lrun[2] = {0.f, 0.f};
    #pragma unroll
    for (int i = 0; i < NT * 4; i++) o[i >> 2][i & 3] = 0.f;
    auto tile = [&](const __half* src, int t0) {
        for (int e = tid; e < 32 * NT; e += 64) {
            const int t = t0 + e / NT;
            *(uint4*)(sm + (e / NT) * ROW + 4 * (e % NT)) =
                t < keys ? *(const uint4*)(src + (size_t)t * kvdim + kv + 8 * (e % NT)) : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    for (int t0 = kfirst; t0 < keys; t0 += 32) {
        tile(kc, t0);
        __syncthreads();
        float c[4][4];
        #pragma unroll
        for (int i = 0; i < 16; i++) c[i >> 2][i & 3] = 0.f;
        #pragma unroll
        for (int s = 0; s < KS; s++)
            #pragma unroll
            for (int t = 0; t < 4; t += 2) {
                unsigned b[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
                    : "r"((unsigned)__cvta_generic_to_shared(sm + (t * 8 + (lane >> 4) * 8 + (lane & 7)) * ROW + 8 * s + ((lane >> 3) & 1) * 4)));
                df_mma(c[t], qa[s], b[0], b[1]);
                df_mma(c[t + 1], qa[s], b[2], b[3]);
            }
        __syncthreads();
        tile(vc, t0);
        float corr[2];
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            const int p = base + rows[r];                              // keys [p - window + 1, p] are visible
            const int lo = window > 0 ? p - window + 1 : 0;
            float mx = DF_NEG;
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                float& x = c[i >> 1][2 * r + (i & 1)];
                const int t = t0 + 8 * (i >> 1) + j2 + (i & 1);
                x = (t <= p && t >= lo) ? x * scale : DF_NEG;
                mx = fmaxf(mx, x);
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float mnew = fmaxf(mrun[r], mx);
            float sum = 0.f;
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                float& x = c[i >> 1][2 * r + (i & 1)];
                x = x <= DF_NEG ? 0.f : expf(x - mnew);
                sum += x;
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            corr[r] = expf(mrun[r] - mnew);
            lrun[r] = lrun[r] * corr[r] + sum;
            mrun[r] = mnew;
        }
        #pragma unroll
        for (int i = 0; i < NT * 4; i++) o[i >> 2][i & 3] *= corr[(i >> 1) & 1];
        __syncthreads();
        #pragma unroll
        for (int u = 0; u < 2; u++) {
            unsigned pw[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) pw[i] = df_pack(make_float2(c[2 * u + (i >> 1)][2 * (i & 1)], c[2 * u + (i >> 1)][2 * (i & 1) + 1]));
            #pragma unroll
            for (int n = 0; n < NT; n += 2) {
                unsigned b[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
                    : "r"((unsigned)__cvta_generic_to_shared(sm + (u * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * ROW + 4 * (n + (lane >> 4)))));
                df_mma(o[n], pw, b[0], b[1]);
                df_mma(o[n + 1], pw, b[2], b[3]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < 2; r++) {
        if (rows[r] >= M) continue;
        const float inv = 1.f / lrun[r];                 // a row always sees itself
        #pragma unroll
        for (int n = 0; n < NT; n++) {
            const float a = o[n][2 * r] * inv, b = o[n][2 * r + 1] * inv;
            const size_t at = (size_t)rows[r] * ostride + (size_t)h * HD + 8 * n + j2;
            *(float2*)(out + at) = make_float2(a, b);
            *(__half2*)(outh + at) = __floats2half2_rn(a, b);
        }
    }
}
#define DK_FLASH(HD) \
extern "C" __global__ void __launch_bounds__(64) dk_flash_##HD(const float* q, const __half* kc, const __half* vc, float* out, \
    __half* outh, const int* pos, const int* slot, int cstride, int kvdim, int group, float scale, int window, int qstride, \
    int ostride, int M) { dk_flash_body<HD>(q, kc, vc, out, outh, pos, slot, cstride, kvdim, group, scale, window, qstride, ostride, M); }
DK_FLASH(64)
DK_FLASH(96)
DK_FLASH(128)
DK_FLASH(256)

// the partials of `nsplit` runs of keys into the answer: grid (heads, rows)
extern "C" __global__ void dk_attn_merge(const float* part, float* out, __half* outh, int hd, int nsplit, int ostride) {
    const int h = blockIdx.x, m = blockIdx.y;
    const float* pp = part + ((size_t)m * gridDim.x + h) * nsplit * (hd + 2);
    float mx = -1e30f;
    for (int z = 0; z < nsplit; z++) mx = fmaxf(mx, pp[z * (hd + 2) + hd]);
    float l = 0.f;
    for (int z = 0; z < nsplit; z++) l += pp[z * (hd + 2) + hd + 1] * expf(pp[z * (hd + 2) + hd] - mx);
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        float acc = 0.f;
        for (int z = 0; z < nsplit; z++) acc += pp[z * (hd + 2) + i] * expf(pp[z * (hd + 2) + hd] - mx);
        float v = acc / l;
        out[(size_t)m * ostride + (size_t)h * hd + i] = v;
        outh[(size_t)m * ostride + (size_t)h * hd + i] = __float2half(v);
    }
}

// ---- feed-forward gate ---------------------------------------------------------------------
// act 0: silu(g) * u; act 1: gelu (tanh form) (g) * u
extern "C" __global__ void dk_glu(const float* g, const float* u, float* o, __half* oh, int n, int act) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = g[i];
    float a = (act == 0) ? x / (1.0f + expf(-x))
                         : 0.5f * x * (1.0f + tanhf(0.7978845608028654f * x * (1.0f + 0.044715f * x * x)));
    float r = a * u[i];
    o[i] = r; oh[i] = __float2half(r);
}
// y[m][i] += b[i] for `total` = rows * n elements
// the same over rows [gate | up] of width 2 * ffn; `total` = rows * ffn
extern "C" __global__ void dk_glu_f(const float* gu, float* o, __half* oh, int ffn, int total, int act) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    size_t r = (size_t)(i / ffn) * 2 * ffn + i % ffn;
    float x = gu[r];
    float a = (act == 0) ? x / (1.0f + expf(-x))
                         : 0.5f * x * (1.0f + tanhf(0.7978845608028654f * x * (1.0f + 0.044715f * x * x)));
    float v = a * gu[r + ffn];
    o[i] = v; oh[i] = __float2half(v);
}
extern "C" __global__ void dk_bias(float* y, const float* b, int n, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) y[i] += b[i % n];
}
// x += a * y: a branch closed by a residual multiplier
extern "C" __global__ void dk_axpy(const float* y, float* x, float a, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) x[i] += a * y[i];
}
extern "C" __global__ void dk_softcap(float* x, int n, float cap) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = cap * tanhf(x[i] / cap);
}
"#;

pub const NAMES: &[&str] = &[
    "dk_embed_f16", "dk_embed_q8", "dk_embed_q6k", "dk_rmsnorm", "dk_norm_add", "dk_headnorm", "dk_to_half",
    "dk_rope", "dk_rope2", "dk_cols", "dk_kv_store", "dk_attn", "dk_attn_g", "dk_qkv_post", "dk_flash_64", "dk_flash_96", "dk_flash_128", "dk_flash_256", "dk_attn_merge", "dk_glu", "dk_glu_f", "dk_bias", "dk_axpy", "dk_softcap",
];
