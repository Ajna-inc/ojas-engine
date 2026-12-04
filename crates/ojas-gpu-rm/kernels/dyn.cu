// Dynamic shared memory, alone and behind a static array.
//
// usage: nvcc -arch=sm_86 -cubin dyn.cu -o dyn_sm86.cubin (and sm_120, dyn_sm120.cubin)
extern "C" __global__ void dyn_only(unsigned* out, unsigned n) {
    extern __shared__ unsigned s[];
    unsigned t = threadIdx.x;
    s[t + n] = t * 3 + blockIdx.x;
    __syncthreads();
    out[blockIdx.x * blockDim.x + t] = s[(t + 1) % blockDim.x + n];
}
extern "C" __global__ void dyn_static(unsigned* out, unsigned n, unsigned k) {
    __shared__ unsigned a[25];
    extern __shared__ unsigned s[];
    unsigned t = threadIdx.x;
    s[t + n] = t * 3 + blockIdx.x;
    a[t % 25] = t + k;
    __syncthreads();
    out[blockIdx.x * blockDim.x + t] = s[(t + 1) % blockDim.x + n] + a[k % 25];
}
