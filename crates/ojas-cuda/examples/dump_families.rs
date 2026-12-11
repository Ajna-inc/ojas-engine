//! Writes every kernel family's source (prelude included) to `<dir>/<family>.cu`, for offline compiles:
//! `dump_families <dir>`; then `nvcc -cubin -arch=sm_120 <dir>/<family>.cu`.
fn main() {
    let dir = std::env::args().nth(1).expect("dump_families <dir>");
    std::fs::create_dir_all(&dir).unwrap();
    for (name, src) in ojas_cuda::kernels::families() {
        std::fs::write(format!("{dir}/{name}.cu"), src).unwrap();
    }
    std::fs::write(format!("{dir}/q8.cu"), ojas_cuda::kernels::q8::source()).unwrap();
}
