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

// out[0] = the argmax of logits[0 .. n) and p[0] = its softmax probability. One block of 1024.
extern "C" __global__ void spec_argmax_p(const float* logits, unsigned* out, float* p, int n) {
    __shared__ float vals[1024];
    __shared__ unsigned idxs[1024];
    const int lid = threadIdx.x, ts = blockDim.x;
    float bv = -3.4e38f; unsigned bi = 0u;
    for (int i = lid; i < n; i += ts) { const float x = logits[i]; if (x > bv) { bv = x; bi = (unsigned)i; } }
    vals[lid] = bv; idxs[lid] = bi;
    __syncthreads();
    for (int off = ts / 2; off > 0; off >>= 1) {
        if (lid < off && (vals[lid + off] > vals[lid] || (vals[lid + off] == vals[lid] && idxs[lid + off] < idxs[lid]))) {
            vals[lid] = vals[lid + off]; idxs[lid] = idxs[lid + off];
        }
        __syncthreads();
    }
    const float mx = vals[0]; const unsigned at = idxs[0];
    __syncthreads();
    float s = 0.f;
    for (int i = lid; i < n; i += ts) s += expf(logits[i] - mx);
    vals[lid] = s;
    __syncthreads();
    for (int off = ts / 2; off > 0; off >>= 1) { if (lid < off) vals[lid] += vals[lid + off]; __syncthreads(); }
    if (lid == 0) { out[0] = at; p[0] = 1.f / vals[0]; }
}

// dst[i] = src[i] for i < n floats (buffer offsets come from the dispatch).
extern "C" __global__ void spec_copy_f32(float* dst, const float* src, unsigned int n) {
    for (unsigned g = blockIdx.x * blockDim.x + threadIdx.x; g < n; g += gridDim.x * blockDim.x) dst[g] = src[g];
}

// out[r] = [a[r] | b[r]] for m rows of d floats: the draft block's combiner input,
// [norm(embedding) | norm(previous hidden)], one 2d-wide row each.
extern "C" __global__ void spec_cat2(const float* a, const float* b, float* out, unsigned d, unsigned m) {
    for (unsigned g = blockIdx.x * blockDim.x + threadIdx.x; g < m * 2 * d; g += gridDim.x * blockDim.x) {
        unsigned r = g / (2 * d), j = g % (2 * d);
        out[g] = j < d ? a[r * d + j] : b[r * d + (j - d)];
    }
}

// hist[(mpos[0] + 1) * d ..] = x[0 .. d): keep the hidden of the position being decoded (the
// position comes from device memory, so the same recorded graph serves every step). Row 0 of
// `hist` stays zero: it is the "previous hidden" of position 0.
extern "C" __global__ void spec_store_row(const float* x, float* hist, const unsigned* mpos, unsigned d) {
    float* dst = hist + (size_t)(mpos[0] + 1) * d;
    for (unsigned g = blockIdx.x * blockDim.x + threadIdx.x; g < d; g += gridDim.x * blockDim.x) dst[g] = x[g];
}
"#;

pub const NAMES: &[&str] = &["spec_argmax_rows", "spec_argmax_p", "spec_copy_f32", "spec_cat2", "spec_store_row"];
