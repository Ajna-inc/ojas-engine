// A kernel that reads constant tables through pointers the loader has to fill in.
//
// nvcc -arch=sm_86 -cubin -o table_sm86.cubin table.cu (and sm_120, table_sm120.cubin)

static __device__ const float halves[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
static __device__ const int steps[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

extern "C" __global__ void lookup(const unsigned int* index, float* out) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int k = index[i];
    out[i] = halves[k & 15u] * 1000.0f + (float)steps[(k >> 4) & 15u];
}
