// Launch-and-wait round trips of the `fill` cubin through NVIDIA's own driver API, the figure
// `ojas-gpu-fill <block> <blocks> <rounds>` is compared with. The context busy-spins.
//
// usage: gcc -O2 -I$CUDA_PATH/include tools/cuda_latency.c -o /tmp/cuda_latency -lcuda
//        /tmp/cuda_latency kernels/fill_sm86.cubin <threads per block> <blocks> <rounds>
#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#define CK(x) do { CUresult r = (x); if (r) { fprintf(stderr, "%s: CUDA error %d\n", #x, r); exit(1); } } while (0)
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec / 1e3; }
static int cmp(const void* a, const void* b) { double x = *(const double*)a, y = *(const double*)b; return (x > y) - (x < y); }
int main(int argc, char** argv) {
    if (argc != 5) { fprintf(stderr, "usage: %s <cubin> <block> <blocks> <rounds>\n", argv[0]); return 2; }
    unsigned block = atoi(argv[2]), grid = atoi(argv[3]), base = 1000; int rounds = atoi(argv[4]);
    CUdevice dev; CUcontext ctx; CUmodule mod; CUfunction f; CUdeviceptr dims; void* out;
    CK(cuInit(0)); CK(cuDeviceGet(&dev, 0));
    CK(cuDevicePrimaryCtxSetFlags(dev, CU_CTX_SCHED_SPIN));
    CK(cuDevicePrimaryCtxRetain(&ctx, dev)); CK(cuCtxSetCurrent(ctx));
    CK(cuModuleLoad(&mod, argv[1])); CK(cuModuleGetFunction(&f, mod, "fill"));
    // the output in pinned host memory, as ours is
    CK(cuMemHostAlloc(&out, (size_t)block * grid * 4, CU_MEMHOSTALLOC_DEVICEMAP));
    CUdeviceptr out_dev; CK(cuMemHostGetDevicePointer(&out_dev, out, 0));
    void* dh; CK(cuMemHostAlloc(&dh, 24, CU_MEMHOSTALLOC_DEVICEMAP)); CK(cuMemHostGetDevicePointer(&dims, dh, 0));
    void* args[] = { &out_dev, &dims, &base };
    double* t = malloc(rounds * sizeof(double));
    for (int i = -100; i < rounds; i++) {
        double a = now();
        CK(cuLaunchKernel(f, grid, 1, 1, block, 1, 1, 0, NULL, args, NULL));
        CK(cuCtxSynchronize());
        if (i >= 0) t[i] = now() - a;
    }
    qsort(t, rounds, sizeof(double), cmp);
    printf("CUDA %d round trips: median %.2f us, 99th percentile %.2f us\n", rounds, t[rounds / 2], t[rounds * 99 / 100]);
    return 0;
}
