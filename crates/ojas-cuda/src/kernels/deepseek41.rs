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
"#;

pub const NAMES: &[&str] = &["ds41_hc_mix", "ds41_sinkhorn", "ds41_collapse", "ds41_post"];
