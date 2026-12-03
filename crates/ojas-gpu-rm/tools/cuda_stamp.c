// The work of `ojas-gpu-stamp` as a CUDA graph.
//
// usage: gcc -O2 -I$CUDA_PATH/include tools/cuda_stamp.c -o /tmp/cuda_stamp -lcuda
//        /tmp/cuda_stamp kernels/stamp_sm86.cubin <block> <blocks>
#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>
#define CK(x) do { CUresult r = (x); if (r) { fprintf(stderr, "%s: CUDA error %d\n", #x, r); exit(1); } } while (0)
#define LINKS 1000
static int cmp(const void* a, const void* b) { double x = *(const double*)a, y = *(const double*)b; return (x > y) - (x < y); }
int main(int argc, char** argv) {
    if (argc != 4) { fprintf(stderr, "usage: %s <cubin> <block> <blocks>\n", argv[0]); return 2; }
    unsigned block = atoi(argv[2]), grid = atoi(argv[3]); size_t n = (size_t)block * grid;
    CUdevice dev; CUcontext ctx; CUmodule mod; CUfunction f; CUstream s; CUgraph g; CUgraphExec ge; CUdeviceptr a, b, log;
    CK(cuInit(0)); CK(cuDeviceGet(&dev, 0)); CK(cuDevicePrimaryCtxSetFlags(dev, CU_CTX_SCHED_SPIN));
    CK(cuDevicePrimaryCtxRetain(&ctx, dev)); CK(cuCtxSetCurrent(ctx));
    CK(cuModuleLoad(&mod, argv[1])); CK(cuModuleGetFunction(&f, mod, "stamp"));
    CK(cuMemAlloc(&a, n * 4)); CK(cuMemAlloc(&b, n * 4)); CK(cuMemAlloc(&log, LINKS * 16)); CK(cuMemsetD32(a, 0, n)); CK(cuStreamCreate(&s, 0));
    CK(cuStreamBeginCapture(s, CU_STREAM_CAPTURE_MODE_GLOBAL));
    for (int i = 0; i < LINKS; i++) {
        CUdeviceptr from = i % 2 ? b : a, to = i % 2 ? a : b, at = log + 16 * i; void* args[] = { &from, &to, &at };
        CK(cuLaunchKernel(f, grid, 1, 1, block, 1, 1, 0, s, args, NULL));
    }
    CK(cuStreamEndCapture(s, &g)); CK(cuGraphInstantiate(&ge, g, 0));
    static unsigned long long t[LINKS * 2]; double period[200], inside[200];
    for (int r = 0; r < 200; r++) {
        CK(cuGraphLaunch(ge, s)); CK(cuStreamSynchronize(s)); CK(cuMemcpyDtoH(t, log, sizeof t));
        period[r] = (double)(t[2 * (LINKS - 1)] - t[0]) / (LINKS - 1);
        double sum = 0; for (int i = 0; i < LINKS; i++) sum += (double)(t[2 * i + 1] - t[2 * i]);
        inside[r] = sum / LINKS;
    }
    qsort(period, 200, sizeof(double), cmp); qsort(inside, 200, sizeof(double), cmp);
    printf("CUDA graph    : start to start %.0f ns; inside the first thread %.0f ns; the rest %.0f ns\n", period[100], inside[100], period[100] - inside[100]);
    return 0;
}
