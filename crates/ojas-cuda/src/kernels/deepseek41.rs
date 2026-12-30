//! The `deepseek41` hyper-connection kernels: the four-stream residual's mix, Sinkhorn
//! normalisation, collapse and post-mix. The CPU oracle is `ojas_arch::deepseek41_ref`.
//!
//! The residual of a token is 4 streams of `D` values, stream-major (`x[t][h][i]`). The mixing
//! vector of a sublayer has 24 entries: 4 pre weights, 4 post weights, 16 comb weights, the
//! last with element `(dst, src)` at `dst + 4 * src`.
//!
//! - `ds41_hc_mix`: one block (256 threads) per token. Sum of squares in f32 (the model's rms
//!   epsilon, 1e-20, is below f16 range, so nothing here is ever f16), 24 dot products of
//!   length `4 D` against the F32 projection, then the affine, sigmoid and scale steps. The
//!   comb entries are left as the raw affine values for `ds41_sinkhorn`.
//!     launch: grid = tokens, block = 256.
//! - `ds41_sinkhorn`: one warp per token, one comb entry per lane (lanes 16..31 idle). Lane
//!   `l` is `(dst = l & 3, src = (l >> 2) & 3)`, so the sums over `dst` are butterflies over
//!   lane bits 0-1 and the sums over `src` over bits 2-3.
//!     launch: grid = ceil(tokens / (block / 32)), block a multiple of 32.
//! - `ds41_collapse`: `out[t][i] = sum_h pre[t][h] * x[t][h][i]`.
//!     launch: 1-D over tokens * D.
//! - `ds41_post`: `out[t][dst][i] = post[t][dst] * y[t][i] + sum_src comb[t][dst, src] *
//!   x[t][src][i]`.
//!     launch: 1-D over tokens * 4 * D.
//!
//! Every pointer precedes every scalar; float scalars are passed as their bit patterns.
pub const BODY: &str = r#"
__device__ __forceinline__ float ds41_sigmoid(float v) { return 1.0f / (1.0f + expf(-v)); }

extern "C" __global__ void ds41_hc_mix(const float* x, const float* fnw, const float* scale,
                                       const float* base, float* pre, float* post, float* comb,
                                       unsigned dim, unsigned rms_eps_bits, unsigned hc_eps_bits) {
    __shared__ float red[8];
    __shared__ float inv_rms;
    __shared__ float m[24];
    const unsigned t = blockIdx.x, tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const float* xt = x + (unsigned long long)t * dim;
    float ss = 0.0f;
    for (unsigned i = tid; i < dim; i += 256u) ss += xt[i] * xt[i];
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0u) red[warp] = ss;
    __syncthreads();
    if (tid == 0u) {
        float s = 0.0f;
        for (int w = 0; w < 8; ++w) s += red[w];
        inv_rms = 1.0f / sqrtf(s / (float)dim + __uint_as_float(rms_eps_bits));
    }
    __syncthreads();
    for (unsigned r = warp; r < 24u; r += 8u) {
        const float* wr = fnw + (unsigned long long)r * dim;
        float a = 0.0f;
        for (unsigned i = lane; i < dim; i += 32u) a += wr[i] * xt[i];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0u) m[r] = a * inv_rms;
    }
    __syncthreads();
    if (tid < 24u) {
        const float eps = __uint_as_float(hc_eps_bits);
        if (tid < 4u) {
            pre[t * 4u + tid] = ds41_sigmoid(m[tid] * scale[0] + base[tid]) + eps;
        } else if (tid < 8u) {
            post[t * 4u + (tid - 4u)] = 2.0f * ds41_sigmoid(m[tid] * scale[1] + base[tid]);
        } else {
            comb[t * 16u + (tid - 8u)] = m[tid] * scale[2] + base[tid];
        }
    }
}

extern "C" __global__ void ds41_sinkhorn(float* comb, unsigned n_tok, unsigned iters,
                                         unsigned hc_eps_bits) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (t >= n_tok) return;
    const float eps = __uint_as_float(hc_eps_bits);
    float v = (lane < 16u) ? comb[t * 16u + lane] : 0.0f;
    // softmax over dst (lane bits 0-1) for each src
    float mx = v;
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    float e = expf(v - mx);
    float s = e;
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    s += __shfl_xor_sync(0xffffffffu, s, 2);
    v = e / s + eps;
    // divide by (sum over src for each dst) + eps
    s = v;
    s += __shfl_xor_sync(0xffffffffu, s, 4);
    s += __shfl_xor_sync(0xffffffffu, s, 8);
    v = v / (s + eps);
    for (unsigned it = 1u; it < iters; ++it) {
        s = v;
        s += __shfl_xor_sync(0xffffffffu, s, 1);
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        v = v / (s + eps);
        s = v;
        s += __shfl_xor_sync(0xffffffffu, s, 4);
        s += __shfl_xor_sync(0xffffffffu, s, 8);
        v = v / (s + eps);
    }
    if (lane < 16u) comb[t * 16u + lane] = v;
}

extern "C" __global__ void ds41_collapse(const float* x, const float* pre, float* out,
                                         unsigned dim, unsigned n_tok) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= (unsigned long long)n_tok * dim) return;
    unsigned t = (unsigned)(gid / dim), i = (unsigned)(gid % dim);
    const float* xt = x + (unsigned long long)t * 4u * dim;
    const float* p = pre + t * 4u;
    out[gid] = p[0] * xt[i] + p[1] * xt[dim + i] + p[2] * xt[2u * dim + i] + p[3] * xt[3u * dim + i];
}

extern "C" __global__ void ds41_post(const float* y, const float* x, const float* post,
                                     const float* comb, float* out, unsigned dim, unsigned n_tok) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= (unsigned long long)n_tok * 4ull * dim) return;
    unsigned t = (unsigned)(gid / (4ull * dim));
    unsigned rem = (unsigned)(gid % (4ull * dim));
    unsigned dst = rem / dim, i = rem % dim;
    const float* xt = x + (unsigned long long)t * 4u * dim;
    const float* c = comb + t * 16u;
    float a = post[t * 4u + dst] * y[(unsigned long long)t * dim + i];
    for (unsigned src = 0; src < 4u; ++src) a += c[dst + 4u * src] * xt[src * dim + i];
    out[gid] = a;
}

// Router: one block (256 threads) per token. `logits = wr[E][d] . f[d]` in f32, `p = sqrt(softplus(logit))`,
// the top-K of `p + bias` (lowest index on a tie), weights are the unbiased `p` of those, divided by
// max(sum, 6.103515625e-5) when `norm`, times `scale`. ids and weights are `[n][K]`.
extern "C" __global__ void ds41_router(const float* f, const float* wr, const float* bias,
                                       unsigned* ids, float* wgt, unsigned d, unsigned n_exp,
                                       unsigned k_sel, unsigned scale_bits, unsigned norm) {
    __shared__ float p[256];
    __shared__ float sel[256];
    const float* ft = f + (unsigned long long)blockIdx.x * d;
    unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    for (unsigned e = warp; e < n_exp; e += 8u) {
        const float* w = wr + (unsigned long long)e * d;
        float a = 0.0f;
        for (unsigned i = lane; i < d; i += 32u) a += w[i] * ft[i];
        a = warp_sum(a);
        if (lane == 0u) {
            float sp = a > 20.0f ? a : log1pf(expf(a));
            float pv = sqrtf(sp);
            p[e] = pv;
            sel[e] = pv + bias[e];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float w[16]; unsigned id[16];
        float sum = 0.0f;
        for (unsigned j = 0; j < k_sel; ++j) {
            unsigned best = 0xffffffffu; float bv = -3.0e38f;
            for (unsigned e = 0; e < n_exp; ++e) {
                bool used = false;
                for (unsigned q = 0; q < j; ++q) used |= (id[q] == e);
                if (!used && sel[e] > bv) { bv = sel[e]; best = e; }
            }
            id[j] = best; w[j] = p[best]; sum += w[j];
        }
        float sc = __uint_as_float(scale_bits);
        float den = norm ? fmaxf(sum, 6.103515625e-5f) : 1.0f;
        for (unsigned j = 0; j < k_sel; ++j) {
            ids[(unsigned long long)blockIdx.x * k_sel + j] = id[j];
            wgt[(unsigned long long)blockIdx.x * k_sel + j] = w[j] / den * sc;
        }
    }
}

// Engram injection: one block per token. kv[t] = [key 0..3 | value], each `d` wide. For each
// stream s, dot = sum_i rms(x_s)[i] * rms(key_s)[i] * gate_w[s][i] / sqrt(d) with parameter-free
// rms norms; gate = sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot)); x_s += value * gate.
extern "C" __global__ void ds41_engram_gate(float* x, const float* kv, const float* gw,
                                            unsigned d, unsigned eps_bits) {
    __shared__ float red[3][8];
    __shared__ float gate[4];
    float eps = __uint_as_float(eps_bits);
    float* xt = x + (unsigned long long)blockIdx.x * 4ull * d;
    const float* kt = kv + (unsigned long long)blockIdx.x * 5ull * d;
    unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    for (unsigned s = 0; s < 4u; ++s) {
        float sxx = 0.0f, skk = 0.0f, sxk = 0.0f;
        for (unsigned i = threadIdx.x; i < d; i += blockDim.x) {
            float a = xt[s * d + i], b = kt[s * d + i];
            sxx += a * a; skk += b * b; sxk += a * b * gw[s * d + i];
        }
        sxx = warp_sum(sxx); skk = warp_sum(skk); sxk = warp_sum(sxk);
        if (lane == 0u) { red[0][warp] = sxx; red[1][warp] = skk; red[2][warp] = sxk; }
        __syncthreads();
        if (threadIdx.x == 0u) {
            float a = 0.0f, b = 0.0f, c = 0.0f;
            for (unsigned w = 0; w < blockDim.x / 32u; ++w) { a += red[0][w]; b += red[1][w]; c += red[2][w]; }
            float dot = c / sqrtf(a / (float)d + eps) / sqrtf(b / (float)d + eps) / sqrtf((float)d);
            float g = copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot);
            gate[s] = 1.0f / (1.0f + expf(-g));
        }
        __syncthreads();
    }
    for (unsigned s = 0; s < 4u; ++s)
        for (unsigned i = threadIdx.x; i < d; i += blockDim.x) xt[s * d + i] += kt[4u * d + i] * gate[s];
}

// out = min(g, lim) * sigmoid(min(g, lim)) * clamp(u, -lim, lim); lim <= 0 is plain SwiGLU.
extern "C" __global__ void ds41_swiglu(const float* g, const float* u, float* out, unsigned n, unsigned lim_bits) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float lim = __uint_as_float(lim_bits);
    float a = g[i], b = u[i];
    if (lim > 0.0f) { a = fminf(a, lim); b = fminf(fmaxf(b, -lim), lim); }
    out[i] = a / (1.0f + expf(-a)) * b;
}

// x[t][s][i] = e[t][i] for the four streams.
extern "C" __global__ void ds41_spread(const float* e, float* x, unsigned d, unsigned n_tok) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (unsigned long long)n_tok * d) return;
    unsigned long long t = i / d; unsigned j = (unsigned)(i % d);
    for (unsigned s = 0; s < 4u; ++s) x[(t * 4ull + s) * d + j] = e[i];
}
"#;

pub const NAMES: &[&str] = &["ds41_hc_mix", "ds41_sinkhorn", "ds41_collapse", "ds41_post", "ds41_router", "ds41_engram_gate", "ds41_swiglu", "ds41_spread"];
