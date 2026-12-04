// The first kernel run on our own driver: each thread writes `base + its index`, and the first
// thread also records the launch dimensions it sees, which come from constant bank 0.
//
// usage: nvcc -arch=sm_86 -cubin fill.cu -o fill_sm86.cubin (and sm_120, fill_sm120.cubin)
extern "C" __global__ void fill(unsigned* out, unsigned* dims, unsigned base) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = base + i;
    if (i == 0) {
        dims[0] = blockDim.x; dims[1] = blockDim.y; dims[2] = blockDim.z;
        dims[3] = gridDim.x; dims[4] = gridDim.y; dims[5] = gridDim.z;
    }
}
