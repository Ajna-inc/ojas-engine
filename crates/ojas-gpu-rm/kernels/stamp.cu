// One link of a timed chain: `out[i] = in[i] + 1`, with the GPU's global timer read by the
// first thread before and after, to split a chain's time into inside and between launches.
//
// usage: nvcc -arch=sm_86 -cubin stamp.cu -o stamp_sm86.cubin (and sm_120, stamp_sm120.cubin)
static __device__ __forceinline__ unsigned long long now() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
extern "C" __global__ void stamp(const volatile unsigned* in, volatile unsigned* out, unsigned long long* log) {
    unsigned long long start = now();
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = in[i] + 1;
    if (i == 0) {
        log[1] = now();
        log[0] = start;
    }
}
