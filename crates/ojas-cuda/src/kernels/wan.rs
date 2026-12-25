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

// y[m, n] = (x[m, :] . w[n, :]) * scale + bias[n] for a few rows (m < 5) of f16 `x` and F8_E4M3 `w` read as
// they lie: a warp to an output, 16 bytes of its row to a lane, f32 sums. `k` is a multiple of 512 and
// `n` is the grid's 8 outputs per block. The weight is read once, as bytes.
extern "C" __global__ void qi_gemv_e4m3(const __half* x, const uint4* w, const float* bias, float* y, float scale, unsigned k, unsigned n, unsigned m) {
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const unsigned o = blockIdx.x * 8 + warp;
    if (o >= n) return;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const uint4* row = w + (unsigned long long)o * (k / 16);
    for (unsigned c = lane; c < k / 16; c += 32) {
        const uint4 q = row[c];
        const unsigned word[4] = {q.x, q.y, q.z, q.w};
        float v[16];
        #pragma unroll
        for (int i = 0; i < 4; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++) v[4 * i + j] = wan_e4m3((word[i] >> (8 * j)) & 255u);
        #pragma unroll
        for (unsigned r = 0; r < 4; r++) {
            if (r >= m) break;
            const __half* xr = x + (unsigned long long)r * k + c * 16;
            float a = 0.f;
            #pragma unroll
            for (int i = 0; i < 16; i++) a += v[i] * __half2float(xr[i]);
            acc[r] += a;
        }
    }
    #pragma unroll
    for (unsigned r = 0; r < 4; r++) {
        float a = acc[r];
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) a += __shfl_xor_sync(0xffffffffu, a, d);
        if (lane == 0 && r < m) y[(unsigned long long)r * n + o] = a * scale + bias[o];
    }
}

// y[i] = the sum of `parts` partial results laid one after the other (`total` values each).
extern "C" __global__ void qi_add_parts(float* y, const float* more, unsigned total, unsigned parts) {
    const unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total) return;
    float a = 0.f;
    for (unsigned p = 0; p < parts; p++) a += more[(unsigned long long)p * total + g];
    y[g] = a;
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

pub const NAMES: &[&str] = &["wan_unpack_e4m3", "wan_clamp_split", "qi_gemv_e4m3", "qi_add_parts"];
