//! Adapter kernels. The two matrix products of the run-time side path reuse `gemm_mm_f16`; what
//! is left is applying each rank entry's scale to the narrow intermediate, and the merge of a dense
//! update into an f16 weight.
pub const BODY: &str = r#"
// h[row][j] *= scale[j] for a row-major [rows][r] intermediate; `total` = rows * r.
extern "C" __global__ void lora_scale_cols(float* h, const float* scale, unsigned total, unsigned r) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) h[i] *= scale[i % r];
}

// w[i] = half(float(w[i]) + strength * d[i]): a dense update added to an f16 weight, the sum
// formed in float and rounded once. A negative strength takes an earlier update back out.
extern "C" __global__ void lora_merge_f16(__half* w, const float* d, unsigned total, unsigned strength_bits) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) w[i] = __float2half(__half2float(w[i]) + __uint_as_float(strength_bits) * d[i]);
}
"#;

pub const NAMES: &[&str] = &["lora_scale_cols", "lora_merge_f16"];
