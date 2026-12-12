//! What the FLUX.2 and Krea-2 transformers need beyond the shared diffusion kernels, over
//! row-major f32 tensors. Offsets into a buffer are given with the buffer at launch. The CPU
//! side of each is in `ojas_diffusion::mmdit` and the two models' references.
pub const BODY: &str = r#"
// out[r, :count] = x[r, :count], rows being in_width and out_width long: splits one stream's
// q, k and v apart, and puts two streams' rows one after the other.
extern "C" __global__ void mmdit_copy2d(const float* x, float* out, unsigned in_width,
    unsigned out_width, unsigned count, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total) return;
    unsigned long long r = g / count;
    unsigned c = g % count;
    out[r * out_width + c] = x[r * in_width + c];
}

// out[r, :count] = silu(x[r, :count]) * x[r, count : 2 count]
extern "C" __global__ void mmdit_silu_gate(const float* x, float* out, unsigned in_width,
    unsigned out_width, unsigned count, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total) return;
    unsigned long long r = g / count;
    unsigned c = g % count;
    float a = x[r * in_width + c];
    out[r * out_width + c] = a / (1.0f + expf(-a)) * x[r * in_width + count + c];
}

// x *= sigmoid(logits), element by element
extern "C" __global__ void mmdit_sigmoid_mul(float* x, const float* logits, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g < total) x[g] /= 1.0f + expf(-logits[g]);
}

// out[t, j] = sum over l of x[t * layers + l, j] * w[l]: one token's text-encoder layers
// weighted into one row.
extern "C" __global__ void mmdit_layer_mix(const float* x, const float* w, float* out,
    unsigned d, unsigned layers, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total) return;
    unsigned t = g / d, j = g % d;
    float s = 0.0f;
    for (unsigned l = 0; l < layers; l++) s += x[((unsigned long long)t * layers + l) * d + j] * w[l];
    out[g] = s;
}
"#;

pub const NAMES: &[&str] = &["mmdit_copy2d", "mmdit_silu_gate", "mmdit_sigmoid_mul", "mmdit_layer_mix"];
