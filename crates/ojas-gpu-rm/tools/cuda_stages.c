// The work of `ojas-gpu-stages` through NVIDIA's driver API, as a captured graph (one launch at a
// time) and as explicit graphs whose stages hold independent kernel nodes, joined by an empty
// node or by an edge from every node of one stage to every node of the next. The context busy-spins.
//
// usage: gcc -O2 -I$CUDA_PATH/include tools/cuda_stages.c -o /tmp/cuda_stages -lcuda
//        /tmp/cuda_stages kernels/inc_sm86.cubin <block> <blocks> <width> <stages, even> <replays>
#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define CK(x) do { CUresult r = (x); if (r) { fprintf(stderr, "%s: CUDA error %d\n", #x, r); exit(1); } } while (0)
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec / 1e3; }
static int cmp(const void* a, const void* b) { double x = *(const double*)a, y = *(const double*)b; return (x > y) - (x < y); }
static CUfunction f; static CUdeviceptr buf[2][16]; static unsigned block, grid; static int width, stages;
static unsigned start(int w, size_t i) { return (unsigned)w * 10000000u + (unsigned)i; }
int main(int argc, char** argv) {
    if (argc != 7) { fprintf(stderr, "usage: %s <cubin> <block> <blocks> <width> <stages> <replays>\n", argv[0]); return 2; }
    block = atoi(argv[2]); grid = atoi(argv[3]); width = atoi(argv[4]); stages = atoi(argv[5]); int replays = atoi(argv[6]);
    if (width < 1 || width > 16 || stages < 2 || stages % 2) return 2;
    size_t n = (size_t)block * grid;
    CUdevice dev; CUcontext ctx; CUmodule mod; CUstream s; CUgraph captured, wide; CUgraphExec exec[3];
    CK(cuInit(0)); CK(cuDeviceGet(&dev, 0));
    CK(cuDevicePrimaryCtxSetFlags(dev, CU_CTX_SCHED_SPIN));
    CK(cuDevicePrimaryCtxRetain(&ctx, dev)); CK(cuCtxSetCurrent(ctx));
    CK(cuModuleLoad(&mod, argv[1])); CK(cuModuleGetFunction(&f, mod, "inc"));
    for (int p = 0; p < 2; p++) for (int w = 0; w < width; w++) CK(cuMemAlloc(&buf[p][w], n * 4));
    CK(cuStreamCreate(&s, 0));
    CK(cuStreamBeginCapture(s, CU_STREAM_CAPTURE_MODE_GLOBAL));
    for (int st = 0; st < stages; st++) for (int w = 0; w < width; w++) {
        void* a[] = { &buf[st % 2][(w + 1) % width], &buf[(st + 1) % 2][w] };
        CK(cuLaunchKernel(f, grid, 1, 1, block, 1, 1, 0, s, a, NULL));
    }
    CK(cuStreamEndCapture(s, &captured));
    CK(cuGraphCreate(&wide, 0));
    CUgraphNode join, nodes[16]; int joined = 0;
    for (int st = 0; st < stages; st++) {
        for (int w = 0; w < width; w++) {
            void* a[] = { &buf[st % 2][(w + 1) % width], &buf[(st + 1) % 2][w] };
            CUDA_KERNEL_NODE_PARAMS p; memset(&p, 0, sizeof p);
            p.func = f; p.gridDimX = grid; p.gridDimY = p.gridDimZ = 1; p.blockDimX = block; p.blockDimY = p.blockDimZ = 1; p.kernelParams = a;
            CK(cuGraphAddKernelNode(&nodes[w], wide, joined ? &join : NULL, joined, &p));
        }
        CK(cuGraphAddEmptyNode(&join, wide, nodes, width)); joined = 1;
    }
    CUgraph edged; CUgraphNode last[16], cur[16];
    CK(cuGraphCreate(&edged, 0));
    for (int st = 0; st < stages; st++) {
        for (int w = 0; w < width; w++) {
            void* a[] = { &buf[st % 2][(w + 1) % width], &buf[(st + 1) % 2][w] };
            CUDA_KERNEL_NODE_PARAMS p; memset(&p, 0, sizeof p);
            p.func = f; p.gridDimX = grid; p.gridDimY = p.gridDimZ = 1; p.blockDimX = block; p.blockDimY = p.blockDimZ = 1; p.kernelParams = a;
            CK(cuGraphAddKernelNode(&cur[w], edged, st ? last : NULL, st ? width : 0, &p));
        }
        memcpy(last, cur, sizeof cur);
    }
    CK(cuGraphInstantiate(&exec[0], captured, 0)); CK(cuGraphInstantiate(&exec[1], wide, 0)); CK(cuGraphInstantiate(&exec[2], edged, 0));
    unsigned* host = malloc(n * 4); double* t = malloc(replays * sizeof(double));
    for (int g = 0; g < 3; g++) {
        for (int w = 0; w < width; w++) {
            for (size_t i = 0; i < n; i++) host[i] = start(w, i);
            CK(cuMemcpyHtoD(buf[0][w], host, n * 4)); CK(cuMemsetD32(buf[1][w], 0, n));
        }
        CK(cuCtxSynchronize());
        for (int r = 0; r < replays; r++) {
            double t0 = now();
            CK(cuGraphLaunch(exec[g], s)); CK(cuStreamSynchronize(s));
            t[r] = now() - t0;
        }
        size_t wrong = 0, total = (size_t)replays * stages;
        for (int w = 0; w < width; w++) {
            CK(cuMemcpyDtoH(host, buf[0][w], n * 4));
            for (size_t i = 0; i < n; i++) wrong += host[i] != start((w + total) % width, i) + (unsigned)total;
        }
        qsort(t, replays, sizeof(double), cmp);
        printf("CUDA graph, %-15s: %s after %d x %d stages of %d; replay median %.1f us, %.3f us per stage\n", g == 0 ? "one at a time" : g == 1 ? "together, join" : "together, edges",
               wrong ? "WRONG VALUES" : "all values right", replays, stages, width, t[replays / 2], t[replays / 2] / stages);
    }
    return 0;
}
