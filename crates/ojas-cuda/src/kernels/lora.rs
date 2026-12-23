//! Adapter kernels. The two matrix products of the run-time side path reuse `gemm_mm_f16`; what
//! is left is applying each rank entry's scale to the narrow intermediate, the outer half of a
//! Kronecker product, a gain on the rows of the output (DoRA), and the merge of a dense update
//! into an f16 weight.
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

// The three below change `count` columns of y[rows][n], from column 0 of the pointer given;
// `total` = rows * count.

// y[m][c] += s * gain[c] * sum_i outer[a][i] * h[m * i1 + i][b], with row a * o2 + b of the
// Kronecker product at c + first. h is the inner product, [rows * i1][o2].
extern "C" __global__ void lora_kron_add(const float* h, const float* outer, const float* gain, float* y,
    unsigned i1, unsigned o2, unsigned n, unsigned count, unsigned first, unsigned total, unsigned s_bits, unsigned gained) {
    const unsigned at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= total) return;
    const unsigned m = at / count, c = at % count, a = (c + first) / o2, b = (c + first) % o2;
    const float* in = h + (size_t)m * i1 * o2 + b;
    const float* w = outer + (size_t)a * i1;
    float sum = 0.f;
    for (unsigned i = 0; i < i1; i++) sum += w[i] * in[(size_t)i * o2];
    if (gained) sum *= gain[c + first];
    y[(size_t)m * n + c] += __uint_as_float(s_bits) * sum;
}

// y[m][c] += s * h[m][c], h [rows][count]
extern "C" __global__ void lora_cols_add(const float* h, float* y, unsigned n, unsigned count, unsigned total, unsigned s_bits) {
    const unsigned at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at < total) y[(size_t)(at / count) * n + at % count] += __uint_as_float(s_bits) * h[at];
}

// y[m][c] += s * (gain[c] * y[m][c] + offset[c])
extern "C" __global__ void lora_rows_gain(float* y, const float* gain, const float* offset, unsigned n, unsigned count, unsigned total, unsigned s_bits) {
    const unsigned at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= total) return;
    const unsigned c = at % count;
    float* v = y + (size_t)(at / count) * n + c;
    *v += __uint_as_float(s_bits) * (gain[c] * *v + offset[c]);
}

extern "C" __global__ void lora_half_to_float(const __half* x, float* y, unsigned total) {
    const unsigned at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at < total) y[at] = __half2float(x[at]);
}
"#;

pub const NAMES: &[&str] = &["lora_scale_cols", "lora_merge_f16", "lora_kron_add", "lora_cols_add", "lora_rows_gain", "lora_half_to_float"];
