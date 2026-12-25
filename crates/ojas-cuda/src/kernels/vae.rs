//! The autoencoders' operators around the convolution (which is `cnn`'s implicit GEMM with
//! tables of its own), over f16 volumes. A volume is read and written through a view: the
//! element offset of pixel (0, 0, 0) and the steps of a frame, a row and a pixel, so that the
//! padded layouts a convolution reads and packed ones are the same to these kernels. Channels
//! are stored in runs of 8, the last run zero-filled. `ojas_diffusion::vae::cpu` is the
//! reference.

pub const BODY: &str = r#"
__device__ __forceinline__ long long vae_at(int t, int y, int x, int base, int st, int sy, int sx) {
    return (long long)base + (long long)t * st + (long long)y * sy + x * sx;
}

__device__ __forceinline__ float vae_silu(float v) { return v / (1.0f + expf(-v)); }

union Vae8 { uint4 u; __half h[8]; };

// Every pixel of a t x h x w volume takes the 8 `cv` channels of pixel (y / fs, x / fs).
// A thread per run of 8 channels.
extern "C" __global__ void vae_copy(const __half* x, __half* y, int total, int h, int w, int cv, int fs,
    int xb, int xt, int xy, int xx, int yb, int yt, int yy, int yx) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int k = i % cv, p = i / cv, px = p % w, py = p / w % h, pt = p / w / h;
    *(uint4*)(y + vae_at(pt, py, px, yb, yt, yy, yx) + k * 8) =
        *(const uint4*)(x + vae_at(pt, py / fs, px / fs, xb, xt, xy, xx) + k * 8);
}

// y += b
extern "C" __global__ void vae_add(__half* y, const __half* b, int total, int h, int w, int cv,
    int yb, int yt, int yy, int yx, int bb, int bt, int by, int bx) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int k = i % cv, p = i / cv, px = p % w, py = p / w % h, pt = p / w / h;
    __half* to = y + vae_at(pt, py, px, yb, yt, yy, yx) + k * 8;
    Vae8 a, c;
    a.u = *(const uint4*)to;
    c.u = *(const uint4*)(b + vae_at(pt, py, px, bb, bt, by, bx) + k * 8);
    #pragma unroll
    for (int j = 0; j < 8; j++) a.h[j] = __float2half(__half2float(a.h[j]) + __half2float(c.h[j]));
    *(uint4*)to = a.u;
}

// y = f x (a new volume, rounded once)
extern "C" __global__ void vae_scale(const __half* x, __half* y, int f, int total, int h, int w, int cv,
    int xb, int xt, int xy, int xx, int yb, int yt, int yy, int yx) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int k = i % cv, p = i / cv, px = p % w, py = p / w % h, pt = p / w / h;
    Vae8 a, c;
    a.u = *(const uint4*)(x + vae_at(pt, py, px, xb, xt, xy, xx) + k * 8);
    float s = __int_as_float(f);
    #pragma unroll
    for (int j = 0; j < 8; j++) c.h[j] = __float2half(s * __half2float(a.h[j]));
    *(uint4*)(y + vae_at(pt, py, px, yb, yt, yy, yx) + k * 8) = c.u;
}

// y = f0 b0 + f1 b1 + f2 b2 + f3 b3, summed in f32 and rounded once (a term with f = 0 reads b0)
extern "C" __global__ void vae_sum4(__half* y, const __half* b0, const __half* b1, const __half* b2, const __half* b3,
    int f0, int f1, int f2, int f3, int total, int h, int w, int cv, int yb, int yt, int yy, int yx,
    int b0b, int b0t, int b0y, int b0x, int b1b, int b1t, int b1y, int b1x,
    int b2b, int b2t, int b2y, int b2x, int b3b, int b3t, int b3y, int b3x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int k = i % cv, p = i / cv, px = p % w, py = p / w % h, pt = p / w / h;
    Vae8 a[4], o;
    a[0].u = *(const uint4*)(b0 + vae_at(pt, py, px, b0b, b0t, b0y, b0x) + k * 8);
    a[1].u = *(const uint4*)(b1 + vae_at(pt, py, px, b1b, b1t, b1y, b1x) + k * 8);
    a[2].u = *(const uint4*)(b2 + vae_at(pt, py, px, b2b, b2t, b2y, b2x) + k * 8);
    a[3].u = *(const uint4*)(b3 + vae_at(pt, py, px, b3b, b3t, b3y, b3x) + k * 8);
    float f[4] = { __int_as_float(f0), __int_as_float(f1), __int_as_float(f2), __int_as_float(f3) };
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        float v = 0.f;
        #pragma unroll
        for (int t = 0; t < 4; t++) v += f[t] * __half2float(a[t].h[j]);
        o.h[j] = __float2half(v);
    }
    *(uint4*)(y + vae_at(pt, py, px, yb, yt, yy, yx) + k * 8) = o.u;
}

// y += f b, rounded once
extern "C" __global__ void vae_axpy(__half* y, const __half* b, int f, int total, int h, int w, int cv,
    int yb, int yt, int yy, int yx, int bb, int bt, int by, int bx) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int k = i % cv, p = i / cv, px = p % w, py = p / w % h, pt = p / w / h;
    __half* to = y + vae_at(pt, py, px, yb, yt, yy, yx) + k * 8;
    Vae8 a, c;
    a.u = *(const uint4*)to;
    c.u = *(const uint4*)(b + vae_at(pt, py, px, bb, bt, by, bx) + k * 8);
    float s = __int_as_float(f);
    #pragma unroll
    for (int j = 0; j < 8; j++) a.h[j] = __float2half(__half2float(a.h[j]) + s * __half2float(c.h[j]));
    *(uint4*)to = a.u;
}

// The offsets an implicit GEMM reads its rows at: for output pixel p = (t, y, x), of its first
// tap in the input and of its place in the output.
extern "C" __global__ void vae_offsets(int* xoff, int* yoff, int total, int h, int w, int st, int s,
    int xb, int xt, int xy, int xx, int yb, int yt, int yy, int yx) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= total) return;
    int px = p % w, py = p / w % h, pt = p / w / h;
    xoff[p] = (int)vae_at(pt * st, py * s, px * s, xb, xt, xy, xx);
    yoff[p] = (int)vae_at(pt, py, px, yb, yt, yy, yx);
}

// Sums and sums of squares of each channel over a run of `per_block` pixels: part[block][c].
// The threads of a block are split between the runs of 8 channels, the pixels between the
// threads of a run.
extern "C" __global__ void __launch_bounds__(256) vae_sums(const __half* x, float2* part, int pixels,
    int per_block, int h, int w, int cv, int xb, int xt, int xy, int xx) {
    __shared__ float sum[256][8];
    __shared__ float sq[256][8];
    const int tid = threadIdx.x, per = 256 / cv, k = tid % cv, j = tid / cv;
    float s[8] = {0, 0, 0, 0, 0, 0, 0, 0}, q[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int first = blockIdx.x * per_block, last = min(first + per_block, pixels);
    if (j < per) {
        for (int p = first + j; p < last; p += per) {
            int px = p % w, py = p / w % h, pt = p / w / h;
            Vae8 v;
            v.u = *(const uint4*)(x + vae_at(pt, py, px, xb, xt, xy, xx) + k * 8);
            #pragma unroll
            for (int c = 0; c < 8; c++) { float f = __half2float(v.h[c]); s[c] += f; q[c] += f * f; }
        }
    }
    #pragma unroll
    for (int c = 0; c < 8; c++) { sum[tid][c] = s[c]; sq[tid][c] = q[c]; }
    __syncthreads();
    if (tid >= cv) return;
    float2* to = part + (long long)blockIdx.x * cv * 8 + tid * 8;
    #pragma unroll
    for (int c = 0; c < 8; c++) {
        float a = 0.f, b = 0.f;
        for (int r = 0; r < per; r++) { a += sum[r * cv + tid][c]; b += sq[r * cv + tid][c]; }
        to[c] = make_float2(a, b);
    }
}

// Mean and reciprocal deviation of each group of `gc` channels from the runs' sums.
extern "C" __global__ void __launch_bounds__(256) vae_gn_stats(const float2* part, float2* stats,
    int blocks, int c, int gc, int pixels, float eps) {
    __shared__ double sum[256];
    __shared__ double sq[256];
    const int tid = threadIdx.x, g = blockIdx.x;
    double s = 0.0, q = 0.0;
    for (int i = tid; i < blocks * gc; i += 256) {
        float2 v = part[(long long)(i / gc) * c + g * gc + i % gc];
        s += v.x;
        q += v.y;
    }
    sum[tid] = s; sq[tid] = q;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (tid < o) { sum[tid] += sum[tid + o]; sq[tid] += sq[tid + o]; }
        __syncthreads();
    }
    if (tid) return;
    double n = (double)pixels * gc, mean = sum[0] / n, var = sq[0] / n - mean * mean;
    stats[g] = make_float2((float)mean, rsqrtf((float)(var > 0.0 ? var : 0.0) + eps));
}

extern "C" __global__ void vae_gn_apply(const __half* x, const float2* stats, const float* wt,
    const float* bias, __half* y, int total, int h, int w, int cv, int gc, int silu,
    int xb, int xt, int xy, int xx, int yb, int yt, int yy, int yx) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int k = i % cv, p = i / cv, px = p % w, py = p / w % h, pt = p / w / h;
    Vae8 v;
    v.u = *(const uint4*)(x + vae_at(pt, py, px, xb, xt, xy, xx) + k * 8);
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        int c = k * 8 + j;
        float2 s = stats[c / gc];
        float f = (__half2float(v.h[j]) - s.x) * s.y * wt[c] + bias[c];
        if (silu) f = vae_silu(f);
        v.h[j] = __float2half(f);
    }
    *(uint4*)(y + vae_at(pt, py, px, yb, yt, yy, yx) + k * 8) = v.u;
}

// Each pixel to unit L2 norm over its channels, times sqrt(channels) and the weight; a warp
// per pixel.
extern "C" __global__ void __launch_bounds__(256) vae_rms(const __half* x, const float* wt, __half* y,
    int pixels, int h, int w, int cv, int silu,
    int xb, int xt, int xy, int xx, int yb, int yt, int yy, int yx) {
    int p = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (p >= pixels) return;
    int px = p % w, py = p / w % h, pt = p / w / h;
    const __half* from = x + vae_at(pt, py, px, xb, xt, xy, xx);
    float s = 0.f;
    for (int k = lane; k < cv; k += 32) {
        Vae8 v;
        v.u = *(const uint4*)(from + k * 8);
        #pragma unroll
        for (int j = 0; j < 8; j++) { float f = __half2float(v.h[j]); s += f * f; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    float scale = sqrtf((float)(cv * 8)) / fmaxf(sqrtf(s), 1e-12f);
    __half* to = y + vae_at(pt, py, px, yb, yt, yy, yx);
    for (int k = lane; k < cv; k += 32) {
        Vae8 v;
        v.u = *(const uint4*)(from + k * 8);
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            float f = __half2float(v.h[j]) * scale * wt[k * 8 + j];
            if (silu) f = vae_silu(f);
            v.h[j] = __float2half(f);
        }
        *(uint4*)(to + k * 8) = v.u;
    }
}

// s[m][np] = q[m][c] . k[np][c] in f32: q . k of the real autoencoders does not fit an f16.
// `np` and `c` are multiples of 32. A 64 x 64 tile per block, 32 of c at a time, on the tensor
// cores with sums in f32; a warp has 32 rows and 16 columns of the tile.
extern "C" __global__ void __launch_bounds__(256) vae_scores(const __half* q, const __half* k, float* s,
    int m, int np, int c) {
    __shared__ uint4 a[256], b[256];
    const int tid = threadIdx.x, cols = (np + 63) / 64;
    const int col = blockIdx.x % cols * 64, row = blockIdx.x / cols * 64;
    const int wr = (tid >> 7) * 32, wc = (tid >> 5 & 3) * 16, g = (tid & 31) >> 2, p = tid & 3;
    const int r = row + tid / 4, t = col + tid / 4;
    float sum[2][2][4] = {};
    for (int d = 0; d < c; d += 32) {
        a[tid] = r < m ? *(const uint4*)(q + (long long)r * c + d + tid % 4 * 8) : make_uint4(0, 0, 0, 0);
        b[tid] = t < np ? *(const uint4*)(k + (long long)t * c + d + tid % 4 * 8) : make_uint4(0, 0, 0, 0);
        __syncthreads();
        #pragma unroll
        for (int h = 0; h < 32; h += 16) {
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                // pairs of halves: 16 to a row of the tile
                const unsigned* A = (const unsigned*)a + (wr + i * 16 + g) * 16 + h / 2 + p;
                const unsigned a0 = A[0], a1 = A[8 * 16], a2 = A[4], a3 = A[8 * 16 + 4];
                #pragma unroll
                for (int j = 0; j < 2; j++) {
                    const unsigned* B = (const unsigned*)b + (wc + j * 8 + g) * 16 + h / 2 + p;
                    float* f = sum[i][j];
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(f[0]), "+f"(f[1]), "+f"(f[2]), "+f"(f[3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(B[0]), "r"(B[4]));
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const int y = row + wr + i * 8 + g;
        if (y >= m) continue;
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            const int x = col + wc + j * 8 + p * 2;
            if (x < np) *(float2*)(s + (long long)y * np + x) = make_float2(sum[i >> 1][j][(i & 1) * 2], sum[i >> 1][j][(i & 1) * 2 + 1]);
        }
    }
}

// Softmax of scale * s over the first n of each row of np; the rest of the row zero.
// A block per row.
extern "C" __global__ void __launch_bounds__(256) vae_softmax(const float* s, __half* out, int n,
    int np, float scale) {
    __shared__ float red[256];
    const int tid = threadIdx.x;
    const float* row = s + (long long)blockIdx.x * np;
    __half* to = out + (long long)blockIdx.x * np;
    float top = -3.4e38f;
    for (int i = tid; i < n; i += 256) top = fmaxf(top, row[i] * scale);
    red[tid] = top;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (tid < o) red[tid] = fmaxf(red[tid], red[tid + o]);
        __syncthreads();
    }
    top = red[0];
    __syncthreads();
    float total = 0.f;
    for (int i = tid; i < n; i += 256) total += __expf(row[i] * scale - top);
    red[tid] = total;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (tid < o) red[tid] += red[tid + o];
        __syncthreads();
    }
    float inv = 1.f / red[0];
    for (int i = tid; i < np; i += 256)
        to[i] = __float2half(i < n ? __expf(row[i] * scale - top) * inv : 0.f);
}

// [rows][c] to [c][np], zero past the rows.
extern "C" __global__ void vae_transpose(const __half* x, __half* y, int total, int rows, int c, int np) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int r = i % np, k = i / np;
    y[i] = r < rows ? x[(long long)r * c + k] : __float2half(0.f);
}

// The shortcut of an upsampling block: output channel k of pixel (t, y, x) is input channel
// (k ft fs fs + sub) / repeats of pixel (t' / ft, y / fs, x / fs), where t' = t + skip.
extern "C" __global__ void vae_dup_up(const __half* x, __half* y, int total, int h, int w, int c,
    int ft, int fs, int skip, int repeats,
    int xb, int xt, int xy, int xx, int yb, int yt, int yy, int yx) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int k = i % c, p = i / c, px = p % w, py = p / w % h, pt = p / w / h;
    int t = pt + skip, sub = ((t % ft) * fs + py % fs) * fs + px % fs;
    y[vae_at(pt, py, px, yb, yt, yy, yx) + k] =
        x[vae_at(t / ft, py / fs, px / fs, xb, xt, xy, xx) + (k * ft * fs * fs + sub) / repeats];
}

// The shortcut of a downsampling block: `group` of the c_in * ft * fs * fs values of a box of
// pixels averaged into each channel; `lead` zero frames in front.
extern "C" __global__ void vae_avg_down(const __half* x, __half* y, int total, int h, int w, int c,
    int ft, int fs, int lead, int group,
    int xb, int xt, int xy, int xx, int yb, int yt, int yy, int yx) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int k = i % c, p = i / c, px = p % w, py = p / w % h, pt = p / w / h;
    const int factor = ft * fs * fs;
    float sum = 0.f;
    for (int m = k * group; m < (k + 1) * group; m++) {
        int ci = m / factor, sub = m % factor, frame = pt * ft + sub / (fs * fs);
        if (frame < lead) continue;
        sum += __half2float(x[vae_at(frame - lead, py * fs + sub / fs % fs, px * fs + sub % fs, xb, xt, xy, xx) + ci]);
    }
    y[vae_at(pt, py, px, yb, yt, yy, yx) + k] = __float2half(sum / group);
}
"#;

pub const NAMES: &[&str] = &[
    "vae_copy",
    "vae_add",
    "vae_scale",
    "vae_axpy",
    "vae_sum4",
    "vae_offsets",
    "vae_sums",
    "vae_gn_stats",
    "vae_gn_apply",
    "vae_rms",
    "vae_scores",
    "vae_softmax",
    "vae_transpose",
    "vae_dup_up",
    "vae_avg_down",
];
