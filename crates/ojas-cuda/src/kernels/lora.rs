//! Adapter kernels. The two matrix products of the run-time side path reuse `gemm_mm_f16`; what
//! is left is applying each rank entry's scale to the narrow intermediate, and the merge of a dense
//! update into an f16 weight.
pub const BODY: &str = r#"
// The largest finite f16. The second product rounds its activations to f16, so a scaled
// intermediate past this would become infinity and turn the whole output row into inf or NaN;
// it is held at the limit instead (a saturated, wrong-in-magnitude but finite value).
#define LORA_F16_MAX 65504.0f

// h[row][j] *= scale[j] for a row-major [rows][r] intermediate; `total` = rows * r. The
// product is clamped to the f16 range (NaN stays NaN: that is the input's, not an overflow).
extern "C" __global__ void lora_scale_cols(float* h, const float* scale, unsigned total, unsigned r) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        const float v = h[i] * scale[i % r];
        h[i] = (v != v) ? v : fminf(fmaxf(v, -LORA_F16_MAX), LORA_F16_MAX);
    }
}

// w[i] = half(float(w[i]) + strength * d[i]): a dense update added to an f16 weight, the sum
// formed in float and rounded once, saturating at the f16 range instead of becoming infinity.
// A negative strength takes an earlier update back out.
extern "C" __global__ void lora_merge_f16(__half* w, const float* d, unsigned total, unsigned strength_bits) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        const float v = __half2float(w[i]) + __uint_as_float(strength_bits) * d[i];
        w[i] = __float2half((v != v) ? v : fminf(fmaxf(v, -LORA_F16_MAX), LORA_F16_MAX));
    }
}
"#;

pub const NAMES: &[&str] = &["lora_scale_cols", "lora_merge_f16"];
