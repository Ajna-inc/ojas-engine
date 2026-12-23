//! The SD 1.5 / SDXL UNet's operators beside the autoencoders' (`kernels::vae`, whose views and
//! runs of 8 channels these share), over f16. `ojas_diffusion::unet::cpu` is the reference.

pub const BODY: &str = r#"
__device__ __forceinline__ long long unet_at(int t, int y, int x, int base, int st, int sy, int sx) {
    return (long long)base + (long long)t * st + (long long)y * sy + x * sx;
}

__device__ __forceinline__ float unet_silu(float v) { return v / (1.0f + expf(-v)); }
__device__ __forceinline__ float unet_gelu(float v) { return 0.5f * v * (1.0f + erff(v * 0.70710678118654752f)); }

union Unet8 { uint4 u; __half h[8]; };

// Sums and sums of squares of each channel over a run of `per_block` pixels of one image:
// part[image][run][c]. A block takes `some` of the `cv` runs of 8 channels, and its threads
// split them and the pixels. Grid: runs of pixels, images, runs of channels.
extern "C" __global__ void __launch_bounds__(256) unet_sums(const __half* x, float2* part, int pixels,
    int per_block, int runs, int w, int cv, int some, int xb, int xt, int xy, int xx) {
    __shared__ float sum[256][8];
    __shared__ float sq[256][8];
    const int first_k = blockIdx.z * some, ks = min(some, cv - first_k);
    const int tid = threadIdx.x, per = 256 / ks, k = tid % ks, j = tid / ks;
    float s[8] = {0, 0, 0, 0, 0, 0, 0, 0}, q[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const int first = blockIdx.x * per_block, last = min(first + per_block, pixels);
    if (j < per) {
        const __half* image = x + xb + (long long)blockIdx.y * xt + (first_k + k) * 8;
        for (int p = first + j; p < last; p += per) {
            Unet8 v;
            v.u = *(const uint4*)(image + (long long)(p / w) * xy + (long long)(p % w) * xx);
            #pragma unroll
            for (int c = 0; c < 8; c++) { float f = __half2float(v.h[c]); s[c] += f; q[c] += f * f; }
        }
    }
    #pragma unroll
    for (int c = 0; c < 8; c++) { sum[tid][c] = s[c]; sq[tid][c] = q[c]; }
    __syncthreads();
    if (tid >= ks) return;
    float2* to = part + ((long long)blockIdx.y * runs + blockIdx.x) * cv * 8 + (first_k + tid) * 8;
    #pragma unroll
    for (int c = 0; c < 8; c++) {
        float a = 0.f, b = 0.f;
        for (int r = 0; r < per; r++) { a += sum[r * ks + tid][c]; b += sq[r * ks + tid][c]; }
        to[c] = make_float2(a, b);
    }
}

// Mean and reciprocal deviation of each group of `gc` channels of each image, of x + shift where
// there is a shift (one value a channel and image). Grid: groups, images.
extern "C" __global__ void __launch_bounds__(256) unet_gn_stats(const float2* part, const __half* shift,
    float2* stats, int runs, int c, int gc, int pixels, float eps, int shifted) {
    __shared__ double sum[256];
    __shared__ double sq[256];
    const int tid = threadIdx.x, g = blockIdx.x;
    part += (long long)blockIdx.y * runs * c;
    shift += (long long)blockIdx.y * c;
    double s = 0.0, q = 0.0;
    for (int i = tid; i < runs * gc; i += 256) {
        const int ch = g * gc + i % gc;
        const float2 v = part[(long long)(i / gc) * c + ch];
        const double e = shifted ? (double)__half2float(shift[ch]) : 0.0;
        s += v.x;
        q += v.y + 2.0 * e * v.x;
        // the terms without x, once a channel
        if (i < gc) { s += pixels * e; q += pixels * e * e; }
    }
    sum[tid] = s; sq[tid] = q;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (tid < o) { sum[tid] += sum[tid + o]; sq[tid] += sq[tid + o]; }
        __syncthreads();
    }
    if (tid) return;
    const double n = (double)pixels * gc, mean = sum[0] / n, var = sq[0] / n - mean * mean;
    stats[blockIdx.y * gridDim.x + g] = make_float2((float)mean, rsqrtf((float)(var > 0.0 ? var : 0.0) + eps));
}

extern "C" __global__ void unet_gn_apply(const __half* x, const __half* shift, const float2* stats,
    const float* wt, const float* bias, __half* y, int total, int h, int w, int cv, int gc, int silu,
    int shifted, int xb, int xt, int xy, int xx, int yb, int yt, int yy, int yx) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int k = i % cv, p = i / cv, px = p % w, py = p / w % h, pt = p / w / h;
    const int groups = cv * 8 / gc;
    Unet8 v;
    v.u = *(const uint4*)(x + unet_at(pt, py, px, xb, xt, xy, xx) + k * 8);
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        const int c = k * 8 + j;
        const float2 s = stats[pt * groups + c / gc];
        float f = __half2float(v.h[j]);
        if (shifted) f += __half2float(shift[(long long)pt * cv * 8 + c]);
        f = (f - s.x) * s.y * wt[c] + bias[c];
        if (silu) f = unet_silu(f);
        v.h[j] = __float2half(f);
    }
    *(uint4*)(y + unet_at(pt, py, px, yb, yt, yy, yx) + k * 8) = v.u;
}

// Layer norm of rows of `d`, a multiple of 8; a warp a row, 8 rows a block.
extern "C" __global__ void __launch_bounds__(256) unet_layer_norm(const __half* x, const float* wt,
    const float* bias, __half* y, int rows, int d, float eps) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, cv = d / 8;
    if (row >= rows) return;
    const uint4* from = (const uint4*)(x + (long long)row * d);
    uint4* to = (uint4*)(y + (long long)row * d);
    auto over_row = [](float s) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        return s;
    };
    float s = 0.f;
    for (int k = lane; k < cv; k += 32) {
        Unet8 v; v.u = from[k];
        #pragma unroll
        for (int j = 0; j < 8; j++) s += __half2float(v.h[j]);
    }
    const float mean = over_row(s) / d;
    s = 0.f;
    for (int k = lane; k < cv; k += 32) {
        Unet8 v; v.u = from[k];
        #pragma unroll
        for (int j = 0; j < 8; j++) { const float f = __half2float(v.h[j]) - mean; s += f * f; }
    }
    const float inv = rsqrtf(over_row(s) / d + eps);
    for (int k = lane; k < cv; k += 32) {
        Unet8 v; v.u = from[k];
        #pragma unroll
        for (int j = 0; j < 8; j++)
            v.h[j] = __float2half((__half2float(v.h[j]) - mean) * inv * wt[k * 8 + j] + bias[k * 8 + j]);
        to[k] = v.u;
    }
}

// y[row, i] = x[row, i] gelu(x[row, n + i]), x being 2n wide; n a multiple of 8.
extern "C" __global__ void unet_geglu(const __half* x, __half* y, int total, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int cv = n / 8, k = i % cv;
    const uint4* row = (const uint4*)x + (long long)(i / cv) * 2 * cv;
    Unet8 a, b;
    a.u = row[k]; b.u = row[cv + k];
    #pragma unroll
    for (int j = 0; j < 8; j++) a.h[j] = __float2half(__half2float(a.h[j]) * unet_gelu(__half2float(b.h[j])));
    ((uint4*)y)[i] = a.u;
}

extern "C" __global__ void unet_silu_f16(__half* x, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) x[i] = __float2half(unet_silu(__half2float(x[i])));
}
"#;

pub const NAMES: &[&str] = &["unet_sums", "unet_gn_stats", "unet_gn_apply", "unet_layer_norm", "unet_geglu", "unet_silu_f16"];
