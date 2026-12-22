//! Kernels for drafted-and-verified decoding: the argmax of every verify row, and the plain
//! copy that puts a saved recurrent state back over the live one after a rejection.
pub const BODY: &str = r#"
// out[r] = index of the largest of logits[r * ld .. r * ld + n), the lowest index among equals
// (the plain single-row argmax's rule, so verify and plain decode break ties the same way).
// One block per row, any power-of-two block size up to 1024.
extern "C" __global__ void spec_argmax_rows(const float* logits, unsigned int* out, int n, int ld) {
    __shared__ float vals[1024];
    __shared__ unsigned int idxs[1024];
    const float* row = logits + (long long)blockIdx.x * ld;
    int lid = threadIdx.x, ts = blockDim.x;
    float bv = -3.4e38f; unsigned int bi = 0xffffffffu;
    for (int i = lid; i < n; i += ts) {
        float x = row[i];
        if (x > bv || bi == 0xffffffffu) { bv = x; bi = (unsigned)i; }
    }
    vals[lid] = bv; idxs[lid] = bi;
    __syncthreads();
    for (int off = ts / 2; off > 0; off >>= 1) {
        if (lid < off) {
            float ov = vals[lid + off]; unsigned int oi = idxs[lid + off];
            if (oi != 0xffffffffu && (idxs[lid] == 0xffffffffu || ov > vals[lid] || (ov == vals[lid] && oi < idxs[lid]))) {
                vals[lid] = ov; idxs[lid] = oi;
            }
        }
        __syncthreads();
    }
    if (lid == 0) out[blockIdx.x] = idxs[0] == 0xffffffffu ? 0u : idxs[0];
}

// dst[i] = src[i] for i < n floats (buffer offsets come from the dispatch).
extern "C" __global__ void spec_copy_f32(float* dst, const float* src, unsigned int n) {
    for (unsigned g = blockIdx.x * blockDim.x + threadIdx.x; g < n; g += gridDim.x * blockDim.x) dst[g] = src[g];
}
"#;

pub const NAMES: &[&str] = &["spec_argmax_rows", "spec_copy_f32"];
