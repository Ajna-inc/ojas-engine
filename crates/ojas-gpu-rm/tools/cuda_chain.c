// The work of `ojas-gpu-chain` through NVIDIA's own driver API: `inc` back and forth between two
// device buffers, launched one by one and then as a captured graph. The context busy-spins.
//
// usage: gcc -O2 -I$CUDA_PATH/include tools/cuda_chain.c -o /tmp/cuda_chain -lcuda
//        /tmp/cuda_chain kernels/inc_sm86.cubin <block> <blocks> <launches, even> <replays>
#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#define CK(x) do { CUresult r = (x); if (r) { fprintf(stderr, "%s: CUDA error %d\n", #x, r); exit(1); } } while (0)
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec / 1e3; }
static int cmp(const void* a, const void* b) { double x = *(const double*)a, y = *(const double*)b; return (x > y) - (x < y); }
static CUfunction f; static CUdeviceptr a, b; static unsigned block, grid; static int links;
static void chain(CUstream s) {
    for (int i = 0; i < links; i++) {
        void* forth[] = { &a, &b }; void* back[] = { &b, &a };
        CK(cuLaunchKernel(f, grid, 1, 1, block, 1, 1, 0, s, i % 2 ? back : forth, NULL));
    }
}
int main(int argc, char** argv) {
    if (argc != 6) { fprintf(stderr, "usage: %s <cubin> <block> <blocks> <launches> <replays>\n", argv[0]); return 2; }
    block = atoi(argv[2]); grid = atoi(argv[3]); links = atoi(argv[4]); int replays = atoi(argv[5]);
    size_t n = (size_t)block * grid;
    CUdevice dev; CUcontext ctx; CUmodule mod; CUstream s; CUgraph g; CUgraphExec ge;
    CK(cuInit(0)); CK(cuDeviceGet(&dev, 0));
    CK(cuDevicePrimaryCtxSetFlags(dev, CU_CTX_SCHED_SPIN));
    CK(cuDevicePrimaryCtxRetain(&ctx, dev)); CK(cuCtxSetCurrent(ctx));
    CK(cuModuleLoad(&mod, argv[1])); CK(cuModuleGetFunction(&f, mod, "inc"));
    CK(cuMemAlloc(&a, n * 4)); CK(cuMemAlloc(&b, n * 4)); CK(cuStreamCreate(&s, 0));
    unsigned* host = malloc(n * 4); double* t = malloc(replays * sizeof(double));
    CK(cuStreamBeginCapture(s, CU_STREAM_CAPTURE_MODE_GLOBAL)); chain(s); CK(cuStreamEndCapture(s, &g));
    CK(cuGraphInstantiate(&ge, g, 0));
    for (int graph = 0; graph < 2; graph++) {
        for (size_t i = 0; i < n; i++) host[i] = i;
        CK(cuMemcpyHtoD(a, host, n * 4));
        for (int r = 0; r < replays; r++) {
            double t0 = now();
            if (graph) CK(cuGraphLaunch(ge, s)); else chain(s);
            CK(cuStreamSynchronize(s));
            t[r] = now() - t0;
        }
        CK(cuMemcpyDtoH(host, a, n * 4));
        size_t wrong = 0; for (size_t i = 0; i < n; i++) wrong += host[i] != (unsigned)(i + (unsigned)replays * links);
        qsort(t, replays, sizeof(double), cmp);
        printf("CUDA %-9s: %s after %d x %d launches; replay median %.1f us, %.3f us per launch\n", graph ? "graph" : "launches",
               wrong ? "WRONG VALUES" : "all values right", replays, links, t[replays / 2], t[replays / 2] / links);
    }
    return 0;
}
