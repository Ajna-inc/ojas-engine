//! Kernels that only recorded steps use: rows of the hidden history found by the positions on the
//! device, and reads that bring the next weight into the L2 while small kernels run.
pub const BODY: &str = r#"
// hist[(mpos[4 r] + 1) * d ..] = x[r * d ..] for m rows
extern "C" __global__ void replay_store_rows(const float* x, float* hist, const unsigned* mpos, unsigned d, unsigned m) {
    for (unsigned g = blockIdx.x * blockDim.x + threadIdx.x; g < m * d; g += gridDim.x * blockDim.x)
        hist[(size_t)(mpos[4 * (g / d)] + 1) * d + g % d] = x[g];
}

// out[r * d ..] = hist[mpos[4 r] * d ..] for m rows: the hidden before each position
extern "C" __global__ void replay_load_rows(const float* hist, float* out, const unsigned* mpos, unsigned d, unsigned m) {
    for (unsigned g = blockIdx.x * blockDim.x + threadIdx.x; g < m * d; g += gridDim.x * blockDim.x)
        out[g] = hist[(size_t)mpos[4 * (g / d)] * d + g % d];
}

// Reads the first n_i KB at each p_i and keeps nothing: a word of every 32-byte sector, a warp a KB,
// in order. `sink` makes the loads count; what lands there means nothing. The shared memory is there
// to be asked for: a kernel with some waits until those without any have left its SM, and the small
// kernels and matmuls this one runs beside have some.
extern "C" __global__ void replay_fetch(
    const unsigned char* p0, const unsigned char* p1, const unsigned char* p2, const unsigned char* p3,
    const unsigned char* p4, const unsigned char* p5, const unsigned char* p6, const unsigned char* p7,
    const unsigned char* p8, const unsigned char* p9, const unsigned char* p10, const unsigned char* p11, unsigned* sink,
    unsigned n0, unsigned n1, unsigned n2, unsigned n3, unsigned n4, unsigned n5,
    unsigned n6, unsigned n7, unsigned n8, unsigned n9, unsigned n10, unsigned n11) {
    const unsigned char* p[12] = {p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11};
    const unsigned n[12] = {n0, n1, n2, n3, n4, n5, n6, n7, n8, n9, n10, n11};
    const unsigned warps = blockDim.x >> 5, step = gridDim.x * warps, first = blockIdx.x * warps + (threadIdx.x >> 5);
    __shared__ unsigned keep[1024];
    unsigned s = 0;
    for (int i = 0; i < 12; i++) {
        const unsigned char* q = p[i] + 32 * (threadIdx.x & 31);
        for (unsigned at = first; at < n[i]; at += step) s ^= __ldg((const unsigned*)(q + ((size_t)at << 10)));
    }
    if (s == 0x5ca1ab1eu) { keep[threadIdx.x] = s; __syncwarp(); *sink = keep[threadIdx.x ^ 1]; }
}
"#;

pub const NAMES: &[&str] = &["replay_store_rows", "replay_load_rows", "replay_fetch"];
