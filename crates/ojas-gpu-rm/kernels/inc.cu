// One link of a dependent chain: `out[i] = in[i] + 1`. Launched back and forth between two
// buffers, any launch that starts before the one it depends on has finished shows up as a wrong
// final value.
//
// usage: nvcc -arch=sm_86 -cubin inc.cu -o inc_sm86.cubin (and sm_120, inc_sm120.cubin)
extern "C" __global__ void inc(const unsigned* in, unsigned* out) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = in[i] + 1;
}
