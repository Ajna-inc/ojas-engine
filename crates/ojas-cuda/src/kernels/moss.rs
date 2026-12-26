//! What the MOSS-Image transformer needs beyond the shared diffusion kernels, over row-major
//! f32 tensors. The CPU side of each is in `ojas_diffusion::moss`.
pub const BODY: &str = r#"
// Split-half rotary in place: inside a head, element i pairs with i + 64. cos and sin are
// [rows, 64], the same for every head; x is [rows, heads * 128].
extern "C" __global__ void moss_rope_split(float* x, const float* cs, const float* sn,
    unsigned heads, unsigned rows) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned per = heads * 64;
    if (g >= rows * per) return;
    unsigned row = g / per, rem = g % per, h = rem / 64, i = rem % 64;
    float* p = x + (unsigned long long)row * heads * 128 + h * 128;
    float a = p[i], b = p[i + 64], c = cs[row * 64 + i], s = sn[row * 64 + i];
    p[i] = c * a - s * b;
    p[i + 64] = s * a + c * b;
}

// out[r, c] = 4 tanh(gate / 4) * sigmoid(gate) * 25 tanh(hidden / 25), the hidden values at
// hidden[r * hw + c] and the gates at gate[r * gw + c], c < count
extern "C" __global__ void moss_situ(const float* hidden, const float* gate, float* out,
    unsigned hw, unsigned gw, unsigned count, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total) return;
    unsigned long long r = g / count;
    unsigned c = g % count;
    float h = hidden[r * hw + c], t = gate[r * gw + c];
    out[g] = 4.0f * tanhf(t / 4.0f) / (1.0f + expf(-t)) * (25.0f * tanhf(h / 25.0f));
}
"#;

pub const NAMES: &[&str] = &["moss_rope_split", "moss_situ"];
