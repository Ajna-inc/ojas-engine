//! The diffusion transformer's own operators, over row-major `[rows, d]` f32 tensors. Modulation
//! vectors are per latent frame: row `r` uses table row `r / tpf`, or `at[r]` in the kernels that
//! end in `_at`. The CPU reference of each is
//! in `ojas_diffusion::ltx::ops` / `rope`.
pub const BODY: &str = r#"
// out = rmsnorm(x) * (1 + scale[f]) + shift[f]; one block per row, warp partial sums.
__device__ __forceinline__ void rms_adaln_row(const float* x, const float* scale,
    const float* shift, float* out, int d, int f, float eps) {
    int m = blockIdx.x, lid = threadIdx.x, ts = blockDim.x, lane = lid & 31, sg = lid >> 5;
    __shared__ float part[32];
    const float* xr = x + (long long)m * d;
    float* outr = out + (long long)m * d;
    float s = 0.0f;
    for (int i = lid; i < d; i += ts) { float v = xr[i]; s += v * v; }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if (lane == 0) part[sg] = s;
    __syncthreads();
    float tot = 0.0f;
    for (int j = 0; j < (ts >> 5); j++) tot += part[j];
    float inv = rsqrtf(tot / (float)d + eps);
    const float* sc = scale + (long long)f * d;
    const float* sh = shift + (long long)f * d;
    for (int i = lid; i < d; i += ts) outr[i] = xr[i] * inv * (1.0f + sc[i]) + sh[i];
}
extern "C" __global__ void dit_rms_adaln(const float* x, const float* scale,
    const float* shift, float* out, int d, int tpf, float eps) {
    rms_adaln_row(x, scale, shift, out, d, blockIdx.x / tpf, eps);
}
extern "C" __global__ void dit_rms_adaln_at(const float* x, const float* scale,
    const float* shift, float* out, const unsigned* at, int d, float eps) {
    rms_adaln_row(x, scale, shift, out, d, at[blockIdx.x], eps);
}

// out = layernorm(x) * (1 + scale[f]) + shift[f], no weights; one block per row.
__device__ __forceinline__ void norm_adaln_row(const float* x, const float* scale,
    const float* shift, float* out, int d, int f, float eps) {
    int m = blockIdx.x, lid = threadIdx.x, ts = blockDim.x, lane = lid & 31, sg = lid >> 5;
    __shared__ float part[32];
    const float* xr = x + (long long)m * d;
    float* outr = out + (long long)m * d;
    auto over_row = [&](float s) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (lane == 0) part[sg] = s;
        __syncthreads();
        float tot = 0.0f;
        for (int j = 0; j < (ts >> 5); j++) tot += part[j];
        __syncthreads();
        return tot / (float)d;
    };
    float s = 0.0f;
    for (int i = lid; i < d; i += ts) s += xr[i];
    const float mean = over_row(s);
    s = 0.0f;
    for (int i = lid; i < d; i += ts) { float v = xr[i] - mean; s += v * v; }
    const float inv = rsqrtf(over_row(s) + eps);
    const float* sc = scale + (long long)f * d;
    const float* sh = shift + (long long)f * d;
    for (int i = lid; i < d; i += ts) outr[i] = (xr[i] - mean) * inv * (1.0f + sc[i]) + sh[i];
}
extern "C" __global__ void dit_norm_adaln(const float* x, const float* scale,
    const float* shift, float* out, int d, int tpf, float eps) {
    norm_adaln_row(x, scale, shift, out, d, blockIdx.x / tpf, eps);
}
// dit_norm_adaln with the result as f16: what the matrix product that follows reads.
extern "C" __global__ void dit_norm_adaln_h(const float* x, const float* scale,
    const float* shift, __half* out, int d, int tpf, float eps) {
    const int f = blockIdx.x / tpf;
    int m = blockIdx.x, lid = threadIdx.x, ts = blockDim.x, lane = lid & 31, sg = lid >> 5;
    __shared__ float part[32];
    const float* xr = x + (long long)m * d;
    __half* outr = out + (long long)m * d;
    auto over_row = [&](float s) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (lane == 0) part[sg] = s;
        __syncthreads();
        float tot = 0.0f;
        for (int j = 0; j < (ts >> 5); j++) tot += part[j];
        __syncthreads();
        return tot / (float)d;
    };
    float s = 0.0f;
    for (int i = lid; i < d; i += ts) s += xr[i];
    const float mean = over_row(s);
    s = 0.0f;
    for (int i = lid; i < d; i += ts) { float v = xr[i] - mean; s += v * v; }
    const float inv = rsqrtf(over_row(s) + eps);
    const float* sc = scale + (long long)f * d;
    const float* sh = shift + (long long)f * d;
    for (int i = lid; i < d; i += ts) outr[i] = __float2half((xr[i] - mean) * inv * (1.0f + sc[i]) + sh[i]);
}
extern "C" __global__ void dit_norm_adaln_at(const float* x, const float* scale,
    const float* shift, float* out, const unsigned* at, int d, float eps) {
    norm_adaln_row(x, scale, shift, out, d, at[blockIdx.x], eps);
}

// y[m, n] = x[m, k] . w[n, k]^T + bias, all in float32, for the small projections into and out
// of the block stack. k and n are multiples of 4; a thread makes a 4x4 tile of y.
extern "C" __global__ void dit_dense_f32(const float* x, const float* w, const float* bias,
    float* y, unsigned m, unsigned k, unsigned n) {
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x, cols = n / 4;
    unsigned row = t / cols * 4, col = t % cols * 4;
    if (row >= m) return;
    float acc[4][4] = {};
    const float4* xr[4];
    const float4* wr[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        xr[i] = reinterpret_cast<const float4*>(x + (size_t)min(row + i, m - 1) * k);
        wr[i] = reinterpret_cast<const float4*>(w + (size_t)(col + i) * k);
    }
    for (unsigned p = 0; p < k / 4; p++) {
        float4 a[4], b[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) { a[i] = xr[i][p]; b[i] = wr[i][p]; }
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            #pragma unroll
            for (int j = 0; j < 4; j++)
                acc[i][j] += a[i].x * b[j].x + a[i].y * b[j].y + a[i].z * b[j].z + a[i].w * b[j].w;
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        if (row + i >= m) break;
        #pragma unroll
        for (int j = 0; j < 4; j++) y[(size_t)(row + i) * n + col + j] = acc[i][j] + bias[col + j];
    }
}

// out = x * (1 + scale[f]) + shift[f]
extern "C" __global__ void dit_modulate(const float* x, const float* scale,
    const float* shift, float* out, unsigned d, unsigned tpf, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total) return;
    unsigned at = (g / d / tpf) * d + g % d;
    out[g] = x[g] * (1.0f + scale[at]) + shift[at];
}

// x += y * gate[f]
extern "C" __global__ void dit_addcmul(float* x, const float* y, const float* gate,
    unsigned d, unsigned tpf, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g < total) x[g] += y[g] * gate[(g / d / tpf) * d + g % d];
}
extern "C" __global__ void dit_addcmul_at(float* x, const float* y, const float* gate,
    const unsigned* at, unsigned d, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g < total) x[g] += y[g] * gate[at[g / d] * d + g % d];
}

// Split-half rotary in place: inside a head, element i pairs with i + hd/2. cos and sin are
// [rows, heads * hd/2].
extern "C" __global__ void dit_rope_split(float* x, const float* cs, const float* sn,
    unsigned heads, unsigned hd, unsigned rows) {
    unsigned hh = hd / 2, per = heads * hh;
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= rows * per) return;
    unsigned row = g / per, rem = g % per, h = rem / hh, i = rem % hh;
    float* p = x + (unsigned long long)row * heads * hd + h * hd;
    float a = p[i], b = p[i + hh], c = cs[g], s = sn[g];
    p[i] = c * a - s * b;
    p[i + hh] = s * a + c * b;
}

// Rotary in place over adjacent pairs: inside a head, element 2i pairs with 2i+1. cos and sin
// are [rows, hd/2], the same for every head.
extern "C" __global__ void dit_rope_pairs(float* x, const float* cs, const float* sn,
    unsigned heads, unsigned hd, unsigned rows) {
    unsigned hh = hd / 2, per = heads * hh;
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= rows * per) return;
    unsigned row = g / per, rem = g % per, i = rem % hh;
    float* p = x + (unsigned long long)row * heads * hd + (rem / hh) * hd + 2 * i;
    float a = p[0], b = p[1], c = cs[row * hh + i], s = sn[row * hh + i];
    p[0] = c * a - s * b;
    p[1] = s * a + c * b;
}

// out[row, :count] = x[row, from : from + count], rows being `width` long
extern "C" __global__ void dit_columns(const float* x, float* out, unsigned width,
    unsigned from, unsigned count, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g < total) out[g] = x[(unsigned long long)(g / count) * width + from + g % count];
}

// out = silu(a) * b
extern "C" __global__ void dit_silu_mul(const float* a, const float* b, float* out, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g < total) out[g] = a[g] / (1.0f + expf(-a[g])) * b[g];
}

// out[row, head, :] *= 2 * sigmoid(logits[row, head])
extern "C" __global__ void dit_head_gate(float* out, const float* logits,
    unsigned heads, unsigned hd, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total) return;
    float l = logits[g / hd];
    out[g] *= 2.0f / (1.0f + expf(-l));
}

// out[i * chunk + j] = in[off[i] + j * stride], or 0 where off[i] < 0. Convolutions gather
// their taps with it, pixel shuffles their sub-positions.
extern "C" __global__ void dit_gather(const float* in, const int* off, float* out,
    unsigned chunk, unsigned stride, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total) return;
    int o = off[g / chunk];
    out[g] = o < 0 ? 0.0f : in[(long long)o + (long long)(g % chunk) * stride];
}

// Space to depth with the channels grouped and averaged: output token i, channel o is the mean over j < g of the
// element ch = o * g + j of the shuffled tensor, whose channel ch = c * k + p (c outermost) of token i is
// in[tab[i * k + p] + c]. g = 1 is the plain shuffle.
extern "C" __global__ void dit_s2d_mean(const float* in, const int* tab, float* out,
    unsigned cin, unsigned k, unsigned g, unsigned total) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= total) return;
    unsigned co = cin * k / g, i = id / co, o = id % co;
    float s = 0.0f;
    for (unsigned j = 0; j < g; j++) {
        unsigned ch = o * g + j;
        s += in[(long long)tab[i * k + ch % k] + ch / k];
    }
    out[id] = s / (float)g;
}

// Depthwise 5x5 binomial blur ([1 4 6 4 1] twice, over 256) of [frames, h, w, c] with stride `s` and zero padding 2, as
// the latent upscaler's rational resampler lowers its picture.
extern "C" __global__ void dit_blur5(const float* in, float* out,
    unsigned h, unsigned w, unsigned c, unsigned s, unsigned oh, unsigned ow, unsigned total) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= total) return;
    unsigned ch = id % c, tok = id / c, x = tok % ow, y = (tok / ow) % oh, t = tok / (ow * oh);
    const float k[5] = {1.0f, 4.0f, 6.0f, 4.0f, 1.0f};
    float acc = 0.0f;
    for (int dy = 0; dy < 5; dy++) {
        int iy = (int)(y * s) + dy - 2;
        if (iy < 0 || iy >= (int)h) continue;
        for (int dx = 0; dx < 5; dx++) {
            int ix = (int)(x * s) + dx - 2;
            if (ix < 0 || ix >= (int)w) continue;
            acc += k[dy] * k[dx] * in[(((long long)t * h + iy) * w + ix) * c + ch];
        }
    }
    out[id] = acc / 256.0f;
}

// Group normalisation of [tokens, groups * gc] in place; one block per group, statistics over
// every token and the group's channels.
extern "C" __global__ void dit_group_norm(float* x, const float* w, const float* b,
    int tokens, int c, int gc, float eps) {
    int group = blockIdx.x, tid = threadIdx.x, ts = blockDim.x;
    __shared__ double sum[256];
    __shared__ double sq[256];
    float* base = x + group * gc;
    int n = tokens * gc;
    double s = 0.0, q = 0.0;
    for (int i = tid; i < n; i += ts) { double v = base[(long long)(i / gc) * c + i % gc]; s += v; q += v * v; }
    sum[tid] = s; sq[tid] = q;
    __syncthreads();
    for (int o = ts >> 1; o > 0; o >>= 1) {
        if (tid < o) { sum[tid] += sum[tid + o]; sq[tid] += sq[tid + o]; }
        __syncthreads();
    }
    double mean = sum[0] / n;
    double var = sq[0] / n - mean * mean;
    float m = (float)mean, inv = rsqrtf((float)(var > 0.0 ? var : 0.0) + eps);
    for (int i = tid; i < n; i += ts) {
        long long at = (long long)(i / gc) * c + i % gc;
        int ch = group * gc + i % gc;
        base[at] = (base[at] - m) * inv * w[ch] + b[ch];
    }
}

// out = silu(a + b); b may be null
extern "C" __global__ void dit_add_silu(const float* a, const float* b, float* out,
    int add, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total) return;
    float v = a[g] + (add ? b[g] : 0.0f);
    out[g] = v / (1.0f + expf(-v));
}

// x = tanh(x), in place
extern "C" __global__ void dit_tanh(float* x, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g < total) x[g] = tanhf(x[g]);
}

// x += sin(x * a[ch])^2 * ib[ch], channel-last
extern "C" __global__ void dit_snake(float* x, const float* a, const float* ib,
    unsigned c, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total) return;
    unsigned ch = g % c;
    float v = x[g];
    float s = sinf(v * a[ch]);
    x[g] = v + ib[ch] * s * s;
}

// x = clamp(x * s, lo, hi)
extern "C" __global__ void dit_scale_clamp(float* x, float s, float lo, float hi, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g < total) x[g] = fminf(fmaxf(x[g] * s, lo), hi);
}

// Depthwise upsampling by r of [len, c]: r * conv_transpose(replicate_pad(x, pad), f), from
// sample `left` of the full output on.
extern "C" __global__ void dit_fir_up(const float* x, const float* f, float* out, int c,
    int len, int k, int r, int pad, int left, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total) return;
    int ch = g % c, n = (int)(g / c) + left;
    int hi = n / r, lo = n - k + 1 > 0 ? (n - k + 1 + r - 1) / r : 0;
    float y = 0.0f;
    for (int i = lo; i <= hi && i < len + 2 * pad; i++) {
        int src = min(max(i - pad, 0), len - 1);
        y += x[(long long)src * c + ch] * f[n - i * r];
    }
    out[g] = (float)r * y;
}

// Depthwise low-pass of [len, c] with stride s over replicate padding of `left` samples.
extern "C" __global__ void dit_fir_down(const float* x, const float* f, float* out, int c,
    int len, int k, int s, int left, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total) return;
    int ch = g % c, m = g / c;
    float y = 0.0f;
    for (int j = 0; j < k; j++) {
        int src = min(max(m * s + j - left, 0), len - 1);
        y += x[(long long)src * c + ch] * f[j];
    }
    out[g] = y;
}

// out = a * b
extern "C" __global__ void dit_mul(const float* a, const float* b, float* out, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g < total) out[g] = a[g] * b[g];
}

// The normalised regular Hadamard rotation of size 256 (four 4x4 levels) over every run of
// 256 values; one block per run.
// One 256-run through the Hadamard rotation inside a warp: a lane holds 16 consecutive
// values, turns the strides 1 and 4 by itself and 16 and 64 by shuffles; no shared memory.
__device__ __forceinline__ void dit_turn_warp(const float* x, float* v) {
    const int lane = threadIdx.x & 31;
    const bool in = lane < 16;
    #pragma unroll
    for (int i = 0; i < 4; i++) *(float4*)(v + 4 * i) = make_float4(0.f, 0.f, 0.f, 0.f);
    if (in) {
        #pragma unroll
        for (int i = 0; i < 4; i++) *(float4*)(v + 4 * i) = *(const float4*)(x + 16 * lane + 4 * i);
    }
    #pragma unroll
    for (int stride = 1; stride < 16; stride *= 4) {
        #pragma unroll
        for (int g = 0; g < 16; g += 4 * stride)
            #pragma unroll
            for (int f = g; f < g + stride; f++) {
                const float a = v[f], b = v[f + stride], c = v[f + 2 * stride], d = v[f + 3 * stride];
                const float h = 0.5f * (a + b + c + d);
                v[f] = h - d; v[f + stride] = h - c; v[f + 2 * stride] = h - b; v[f + 3 * stride] = h - a;
            }
    }
    #pragma unroll
    for (int step = 1; step < 16; step *= 4) {
        const int p = (lane / step) % 4, first = lane - p * step;
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            const float a = __shfl_sync(~0u, v[j], first), b = __shfl_sync(~0u, v[j], first + step);
            const float c = __shfl_sync(~0u, v[j], first + 2 * step), d = __shfl_sync(~0u, v[j], first + 3 * step);
            const float mirrored = p == 0 ? d : p == 1 ? c : p == 2 ? b : a;
            v[j] = 0.5f * (a + b + c + d) - mirrored;
        }
    }
}
// The inputs of an int8 matrix whose weights were quantised in the rotated basis: rows of
// `k` values, rotated, then each row scaled to int8. Two passes over x: the first finds
// each row's largest magnitude (`top`, zeroed by the caller, as the bits of an f32: they
// order as the values do), the second quantises. A warp takes a run of 256;
// grid = ceil(rows * k / 256 / 8).
extern "C" __global__ void __launch_bounds__(256) dit_turn_top(const float* x, int* top, int rows, int k) {
    const long long run = (long long)blockIdx.x * 8 + (threadIdx.x >> 5), base = run * 256;
    if (base >= (long long)rows * k) return;
    float v[16];
    dit_turn_warp(x + base, v);
    float most = 0.f;
    if ((threadIdx.x & 31) < 16) {
        #pragma unroll
        for (int i = 0; i < 16; i++) most = fmaxf(most, fabsf(v[i]));
    }
    #pragma unroll
    for (int s = 8; s; s >>= 1) most = fmaxf(most, __shfl_xor_sync(~0u, most, s));
    if ((threadIdx.x & 31) == 0) atomicMax(top + base / k, __float_as_int(most));
}
extern "C" __global__ void __launch_bounds__(256) dit_turn_q8(const float* x, const int* top, float* scale, signed char* y, int rows, int k) {
    const int lane = threadIdx.x & 31;
    const long long run = (long long)blockIdx.x * 8 + (threadIdx.x >> 5), base = run * 256;
    if (base >= (long long)rows * k) return;
    const long long row = base / k;
    float v[16];
    dit_turn_warp(x + base, v);
    const float most = __int_as_float(top[row]);
    const float to = most > 0.f ? 127.f / most : 0.f;
    if (lane < 16) {
        union { uint4 u; signed char b[16]; } out;
        #pragma unroll
        for (int i = 0; i < 16; i++) out.b[i] = (signed char)max(-127, min(127, __float2int_rn(v[i] * to)));
        *(uint4*)(y + base + 16 * lane) = out.u;
    }
    if (lane == 0 && base % k == 0) scale[row] = most / 127.f;
}
extern "C" __global__ void dit_hadamard256(const float* x, float* y) {
    __shared__ float a[256];
    __shared__ float b[256];
    const unsigned long long base = (unsigned long long)blockIdx.x * 256;
    const int i = threadIdx.x;
    a[i] = x[base + i];
    __syncthreads();
    float* from = a;
    float* to = b;
    for (int stride = 1; stride < 256; stride *= 4) {
        const int p = (i / stride) % 4, first = i - p * stride;
        float s = from[first] + from[first + stride] + from[first + 2 * stride] + from[first + 3 * stride];
        to[i] = 0.5f * s - from[first + (3 - p) * stride];
        __syncthreads();
        float* t = from; from = to; to = t;
    }
    y[base + i] = from[i];
}

// Attention of query `row`, at position `pos + row`, over the keys of the `window - 1`
// positions before it and its own, unscaled; `k` and `v` are indexed by position. Positions in
// [lo, hi) also see the rest of that range. One block per (row, head): scores first, then each
// thread sums its own dimensions.
extern "C" __global__ void dit_causal_attention(const float* q, const float* k, const float* v,
    float* out, unsigned hd, unsigned heads, unsigned kv_heads, unsigned window, unsigned pos,
    unsigned lo, unsigned hi) {
    __shared__ float prob[4096];
    __shared__ float part[8];
    const unsigned row = blockIdx.x, head = blockIdx.y, kvh = head / (heads / kv_heads);
    const unsigned at = pos + row;
    const unsigned first = at + 1 > window ? at + 1 - window : 0;
    const unsigned n = (at >= lo && at < hi ? hi : at + 1) - first;
    const float* qr = q + ((unsigned long long)row * heads + head) * hd;
    const unsigned tid = threadIdx.x, ts = blockDim.x;
    for (unsigned j = tid; j < n; j += ts) {
        const float* kr = k + ((unsigned long long)(first + j) * kv_heads + kvh) * hd;
        float s = 0.0f;
        for (unsigned d = 0; d < hd; d++) s += qr[d] * kr[d];
        prob[j] = s;
    }
    __syncthreads();
    float mx = -3.4e38f;
    for (unsigned j = tid; j < n; j += ts) mx = fmaxf(mx, prob[j]);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((tid & 31) == 0) part[tid >> 5] = mx;
    __syncthreads();
    for (unsigned w = 0; w < (ts >> 5); w++) mx = fmaxf(mx, part[w]);
    __syncthreads();
    float sum = 0.0f;
    for (unsigned j = tid; j < n; j += ts) { float p = expf(prob[j] - mx); prob[j] = p; sum += p; }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if ((tid & 31) == 0) part[tid >> 5] = sum;
    __syncthreads();
    sum = 0.0f;
    for (unsigned w = 0; w < (ts >> 5); w++) sum += part[w];
    float* or_ = out + ((unsigned long long)row * heads + head) * hd;
    for (unsigned d = tid; d < hd; d += ts) {
        float acc = 0.0f;
        for (unsigned j = 0; j < n; j++) acc += prob[j] * v[((unsigned long long)(first + j) * kv_heads + kvh) * hd + d];
        or_[d] = acc / sum;
    }
}
"#;

pub const NAMES: &[&str] = &["dit_rms_adaln", "dit_rms_adaln_at", "dit_dense_f32", "dit_norm_adaln", "dit_norm_adaln_h", "dit_norm_adaln_at", "dit_modulate", "dit_addcmul", "dit_addcmul_at", "dit_rope_split", "dit_rope_pairs", "dit_columns", "dit_silu_mul", "dit_head_gate", "dit_gather", "dit_s2d_mean", "dit_blur5", "dit_group_norm", "dit_add_silu", "dit_tanh", "dit_snake", "dit_scale_clamp", "dit_fir_up", "dit_fir_down", "dit_mul", "dit_turn_top", "dit_turn_q8", "dit_hadamard256", "dit_causal_attention"];
