//! Kernels of the Wan video transformers beyond what the other families hold.
pub const BODY: &str = r#"
// F8_E4M3 (sign, 4 exponent bits biased by 7, 3 of mantissa; S.1111.111 is NaN) to half,
// times the tensor's scale: what a float matmul reads of an fp8 weight. The product is
// formed in float and rounded once. `total` is a multiple of 4.
__device__ __forceinline__ float wan_e4m3(unsigned b) {
    const unsigned s = (b & 0x80u) << 24, e = (b >> 3) & 15u, m = b & 7u;
    if (e == 0) return __uint_as_float(s | __float_as_uint((float)m * (1.0f / 512.0f)));
    if (e == 15 && m == 7) return __uint_as_float(0x7fc00000u);
    return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
}
extern "C" __global__ void wan_unpack_e4m3(const unsigned* w, unsigned* out, float scale, unsigned total) {
    const unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total / 4) return;
    const unsigned four = w[g];
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        const __half2 two = __halves2half2(__float2half(wan_e4m3((four >> (16 * i)) & 255u) * scale),
                                           __float2half(wan_e4m3((four >> (16 * i + 8)) & 255u) * scale));
        out[2 * (unsigned long long)g + i] = *reinterpret_cast<const unsigned*>(&two);
    }
}

// f32 rows as two f16 rows, `lo` clamped to +-16 and `hi` the rest over 8192; `flag` is set
// if any element needed the second. (Qwen-Image's feed-forward makes values of 1e7 in a few
// places, which an f16 row cannot hold.)
extern "C" __global__ void wan_clamp_split(const float* src, __half* lo, __half* hi, unsigned* flag, unsigned n) {
    const unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n) return;
    const float v = src[g];
    const float c = fminf(fmaxf(v, -16.0f), 16.0f);
    const float r = v - c;
    lo[g] = __float2half_rn(c);
    hi[g] = __float2half_rn(r * (1.0f / 8192.0f));
    if (r != 0.0f) atomicOr(flag, 1u);
}
"#;

pub const NAMES: &[&str] = &["wan_unpack_e4m3", "wan_clamp_split"];
