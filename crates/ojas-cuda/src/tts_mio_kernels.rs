//! Kernels the Qwen3-style audio-token model (`crate::tts_llm`) needs beyond the Llama ones: the
//! RMS norm of every query and key head before the rotation. Activations are f32 numbers holding
//! bfloat16 values, as everywhere in the runner.

pub const SRC: &str = r#"
__device__ __forceinline__ float qb(float x) {
    unsigned u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return x;
    u += 0x7fffu + ((u >> 16) & 1u);
    return __uint_as_float(u & 0xffff0000u);
}

// qkv [t][(NH + 2 KV) * 128]: every query head (h < NH) and key head (NH <= h < NH + KV) of token t is
// scaled by 1 / rms(head) and the per-dimension weight (query norm or key norm), rounded as the reference does:
// the normalised value to bfloat16, then the product with the weight. grid (NH + KV, tokens), 128 threads.
extern "C" __global__ void __launch_bounds__(128) mio_qknorm(float* qkv, const float* qn, const float* kn, int NH, int KV, float eps) {
    __shared__ float red[4];
    __shared__ float rinv;
    int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    float* p = qkv + (long long)t * (NH + 2 * KV) * 128 + h * 128;
    float v = p[d];
    float ss = v * v;
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    if (d == 0) rinv = rsqrtf((red[0] + red[1] + red[2] + red[3]) / 128.f + eps);
    __syncthreads();
    const float* w = h < NH ? qn : kn;
    p[d] = qb(qb(v * rinv) * w[d]);
}
"#;
