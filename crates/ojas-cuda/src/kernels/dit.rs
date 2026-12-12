//! The diffusion transformer's own operators, over row-major `[rows, d]` f32 tensors. Modulation
//! vectors are per latent frame: row `r` uses table row `r / tpf`. The CPU reference of each is
//! in `ojas_diffusion::ltx::ops` / `rope`.
pub const BODY: &str = r#"
// out = rmsnorm(x) * (1 + scale[f]) + shift[f]; one block per row, warp partial sums.
extern "C" __global__ void dit_rms_adaln(const float* x, const float* scale,
    const float* shift, float* out, int d, int tpf, float eps) {
    int m = blockIdx.x, lid = threadIdx.x, ts = blockDim.x, lane = lid & 31, sg = lid >> 5;
    __shared__ float part[32];
    const float* xr = x + (long long)m * d;
    float* outr = out + (long long)m * d;
    float s = 0.0f;
    for (int i = lid; i < d; i += ts) { float v = xr[i]; s += v * v; }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if (lane == 0) part[sg] = s;
    __syncthreads();
    float tot = 0.0f;
    for (int j = 0; j < (ts >> 5); j++) tot += part[j];
    float inv = rsqrtf(tot / (float)d + eps);
    const float* sc = scale + (long long)(m / tpf) * d;
    const float* sh = shift + (long long)(m / tpf) * d;
    for (int i = lid; i < d; i += ts) outr[i] = xr[i] * inv * (1.0f + sc[i]) + sh[i];
}

// out = x * (1 + scale[f]) + shift[f]
extern "C" __global__ void dit_modulate(const float* x, const float* scale,
    const float* shift, float* out, unsigned d, unsigned tpf, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total) return;
    unsigned at = (g / d / tpf) * d + g % d;
    out[g] = x[g] * (1.0f + scale[at]) + shift[at];
}

// x += y * gate[f]
extern "C" __global__ void dit_addcmul(float* x, const float* y, const float* gate,
    unsigned d, unsigned tpf, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g < total) x[g] += y[g] * gate[(g / d / tpf) * d + g % d];
}

// Split-half rotary in place: inside a head, element i pairs with i + hd/2. cos and sin are
// [rows, heads * hd/2].
extern "C" __global__ void dit_rope_split(float* x, const float* cs, const float* sn,
    unsigned heads, unsigned hd, unsigned rows) {
    unsigned hh = hd / 2, per = heads * hh;
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= rows * per) return;
    unsigned row = g / per, rem = g % per, h = rem / hh, i = rem % hh;
    float* p = x + (unsigned long long)row * heads * hd + h * hd;
    float a = p[i], b = p[i + hh], c = cs[g], s = sn[g];
    p[i] = c * a - s * b;
    p[i + hh] = s * a + c * b;
}

// out[row, head, :] *= 2 * sigmoid(logits[row, head])
extern "C" __global__ void dit_head_gate(float* out, const float* logits,
    unsigned heads, unsigned hd, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total) return;
    float l = logits[g / hd];
    out[g] *= 2.0f / (1.0f + expf(-l));
}
"#;

pub const NAMES: &[&str] = &["dit_rms_adaln", "dit_modulate", "dit_addcmul", "dit_rope_split", "dit_head_gate"];
