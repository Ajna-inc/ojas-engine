//! Print the CUDA source of a kernel family, e.g. for the registers and spills its entries take:
//! `kernel_source pq_wide > k.cu && nvcc -arch=sm_86 --resource-usage -c k.cu -o /dev/null`.
fn main() {
    let family = std::env::args().nth(1).expect("a kernel family");
    print!("{}", ojas_cuda::kernels::family_source(&family).expect("an unknown family"));
}
