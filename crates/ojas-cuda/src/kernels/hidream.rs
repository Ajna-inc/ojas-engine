//! What HiDream's mixture of experts needs beyond the shared diffusion kernels, over row-major f32
//! tensors: the gate (softmax over the experts' logits of a row, the largest ones kept with their
//! probabilities), and moving rows to and from an expert's own batch. The CPU side is
//! `ojas_diffusion::hidream`.
pub const BODY: &str = r#"
// weights[r, e] = the softmax probability of expert e for row r when e is one of the row's `active` largest, else 0.
// One block per row, 256 threads; the logits are x[r] . w[e] (w is [experts, d]); at most 8 experts.
extern "C" __global__ void hidream_gate(const float* x, const float* w, float* weights, unsigned d,
    unsigned experts, unsigned active) {
    __shared__ float part[8][32];
    __shared__ float logit[8];
    const unsigned r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (unsigned e = 0; e < experts; e++) {
        float s = 0.0f;
        for (unsigned i = tid; i < d; i += blockDim.x) s += x[(unsigned long long)r * d + i] * w[(unsigned long long)e * d + i];
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) part[e][warp] = s;
    }
    __syncthreads();
    if (tid == 0) {
        float p[8], mx = -1e30f;
        for (unsigned e = 0; e < experts; e++) {
            float s = 0.0f;
            for (unsigned k = 0; k < blockDim.x / 32; k++) s += part[e][k];
            p[e] = s; mx = fmaxf(mx, s);
        }
        float sum = 0.0f;
        for (unsigned e = 0; e < experts; e++) { p[e] = expf(p[e] - mx); sum += p[e]; }
        for (unsigned e = 0; e < experts; e++) {
            // rank of e: the experts with a larger probability, or an equal one and a smaller index
            unsigned rank = 0;
            for (unsigned o = 0; o < experts; o++) rank += (p[o] > p[e]) || (p[o] == p[e] && o < e);
            weights[(unsigned long long)r * experts + e] = rank < active ? p[e] / sum : 0.0f;
        }
    }
}

// out[i, :] = in[rows[i], :] for i < count
extern "C" __global__ void hidream_gather_rows(const float* in, const unsigned* rows, float* out,
    unsigned d, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total) return;
    out[g] = in[(unsigned long long)rows[g / d] * d + g % d];
}

// out[rows[i], :] += y[i, :] * w[i]
extern "C" __global__ void hidream_add_rows(float* out, const float* y, const unsigned* rows,
    const float* w, unsigned d, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total) return;
    out[(unsigned long long)rows[g / d] * d + g % d] += y[g] * w[g / d];
}
"#;

pub const NAMES: &[&str] = &["hidream_gate", "hidream_gather_rows", "hidream_add_rows"];
