//! CNN inference kernels, ported from the reference framework 2.8.0 ATen (BSD-3-Clause,
//! `ba56102387ef21a3b04b357e5b183d48f0afefc7`; notice in
//! `third_party/pytorch-LICENSE`). the reference framework is the bit-exact reference: every entry
//! reproduces the per-element arithmetic of the named upstream kernel, including the
//! fp16 "compute in float, round once" rule (`opmath_type<half>` /
//! `acc_type<half, true>` are `float`). The launch layout is local to this crate and
//! does not change the bits, since each output element (or softmax slice) is computed
//! independently in the upstream order.
//!
//! Each kernel is written once in `BODY` and expanded per precision by [`expand`]:
//! `@T@` is the storage type, `@S@` the entry-name suffix (`""` for f32, `"_f16"` for
//! half), and `LD(p, i)` / `ST(p, i, v)` load a float from / store a float into
//! storage (for half: `__half2float` / `__float2half`, round-to-nearest-even as the
//! upstream `static_cast<half>` does).
//!
//! Convention (shared with every family): buffers first, then `int` / `float`
//! constants (floats cross as `f32::to_bits()`). Launch: 1-D,
//! `grid = ceil(n / block)`, any `block`.

pub const BODY: &str = r#"
// ---- ATen DepthwiseConv2d.cu / Activation*Kernel.cu / UnarySpecialOpsKernel.cu:
// activation codes shared by cnn_bias_act and cnn_act.
//   0 none | 1 SiLU  x/(1+exp(-x))  | 2 sigmoid 1/(1+exp(-x)) | 3 ReLU (NaN kept)
//   4 tanh | 5 sqrt | 6 erf | 7 GELU 0.5x(1+erf(x/√2)) | 9 hardswish x·relu6(x+3)/6
//   10 neg | 11 exp | 12 log   (DETR heads: inverse sigmoid, the GELU MLPs)
__device__ __forceinline__ int cnn_imin(int a, int b) { return a < b ? a : b; }
// float → unsigned with the same order (TopK's radix select)
__device__ __forceinline__ unsigned cnn_order_key(float v) {
    unsigned b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Conv epilogue code 13: max(v, floor[c]), the floors stored after the bias in
// the bias buffer. ReLU followed by a positive scale and a shift (HGNetv2's
// LearnableAffineBlock) with the scale folded into the weights: s·relu(z)+t
// = max(s·z + t, t).
#define CNN_ACT_FLOOR 13

__device__ __forceinline__ float cnn_act_f(float x, int act) {
    if (act == 1) return x / (1.0f + expf(-x));
    if (act == 2) return 1.0f / (1.0f + expf(-x));
    if (act == 3) return x < 0.0f ? 0.0f : x;
    if (act == 4) return tanhf(x);
    if (act == 5) return sqrtf(x);
    if (act == 6) return erff(x);
    if (act == 7) return 0.5f * x * (1.0f + erff(x * 0.70710678118654752f));
    if (act == 8) return fminf(fmaxf(x / 6.0f + 0.5f, 0.0f), 1.0f);
    if (act == 9) return x * fminf(fmaxf(x + 3.0f, 0.0f), 6.0f) / 6.0f;
    if (act == 10) return -x;
    if (act == 11) return expf(x);
    if (act == 12) return logf(x);
    if (act == 14) return 0.5f * x * (1.0f + tanhf(0.79788456f * (x + 0.044715f * x * x * x)));
    return x;
}

// Conv epilogue: `out.add_(bias.view(1,C,1,1))` then the activation, in one
// pass. The add rounds to storage first (upstream stores the sum as @T@
// before SiLU reads it back), then the activation runs in float.
// n = N*C*plane, in place on the conv output.
extern "C" __global__ void cnn_bias_act@S@(@T@* x, const @T@* bias, int n, int plane,
                                         int ch, int act) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int c = (i / plane) % ch;
    ST(x, i, LD(x, i) + LD(bias, c));
    if (act != 0) ST(x, i, cnn_act_f(LD(x, i), act));
}

// cnn_matmul and then cnn_bias_act over its result in one pass, for a 1x1 conv on a
// 1x1 map: y[r, c] = a[r, :] . bm[:, c], then the bias and the activation, each result
// rounded to storage before the next reads it, as the two kernels round. astride: the distance of
// two rows of a (k when packed; the image size when a is a 1x1 padded-NHWC image read where it lies).
extern "C" __global__ void cnn_matmul_act@S@(const @T@* a, const @T@* bm, const @T@* bias, @T@* y,
                                           int total, int k, int nn, int act, int astride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int col = i % nn, row = i / nn;
    const @T@* ar = a + (long long)row * astride;
    const @T@* bc = bm + col;
    float acc = 0.0f;
    for (int kk = 0; kk < k; kk++) acc += LD(ar, kk) * LD(bc, (long long)kk * nn);
    ST(y, i, acc);
    ST(y, i, LD(y, i) + LD(bias, col));
    if (act != 0) ST(y, i, cnn_act_f(LD(y, i), act));
}

// NHWC depthwise k x k convolution (groups == channels, multiplier 1), any
// padding/stride per axis: taps outside the logical h x w image are skipped,
// so the op's pads may exceed the storage border. Float accumulation,
// kH-then-kW like DepthwiseConv2d.cu; bias/activation via cnn_bias_act_nhwc.
// Block = (image*out_h + oy, element chunk); thread = one (ox, c) element.
// grid = (N*out_h, ceil(out_w*ch/256)), block = 256.
extern "C" __global__ void cnn_dwconv_nhwc@S@(const @T@* x, const @T@* weight, @T@* y,
                                            int nimg, int ch, int h, int w, int ipad,
                                            int wp, int img, int out_h, int out_w, int k,
                                            int sh, int sw, int pt, int pl, int opad,
                                            int owp, int oimg, int ics, int ocs) {
    int n = blockIdx.x / out_h, oy = blockIdx.x % out_h;
    int e = blockIdx.y * 256 + threadIdx.x;
    __shared__ float sW[2304];
    int kk = k * k;
    int wc = kk * ch < 2304 ? kk * ch : 2304;
    for (int idx = threadIdx.x; idx < wc; idx += 256) sW[idx] = LD(weight, idx);
    __syncthreads();
    if (n >= nimg || e >= out_w * ch) return;
    int ox = e / ch, c = e % ch;
    long long xb = (long long)n * img + c;
    float v = 0.0f;
    for (int ky = 0; ky < k; ky++) {
        int iy = oy * sh - pt + ky;
        if (iy < 0 || iy >= h) continue;
        for (int kx = 0; kx < k; kx++) {
            int ix = ox * sw - pl + kx;
            if (ix < 0 || ix >= w) continue;
            float wv = (c + 1) * kk <= wc ? sW[c * kk + ky * k + kx] : LD(weight, c * kk + ky * k + kx);
            v += wv * LD(x, xb + ((long long)(iy + ipad) * wp + ix + ipad) * ics);
        }
    }
    ST(y, (long long)n * oimg + ((long long)(oy + opad) * owp + ox + opad) * ocs + c, v);
}

// ---- padded-NHWC spatial kernels (executor storage: see conv::Storage) ----
// Image i of a storage (pad, wp, img) holds pixel (y, x) channel c at
// i*img + ((y + pad)*wp + x + pad)*C + c. One thread per output element.

// Max pool on padded NHWC; window bounds are the logical image (pads from the
// op, not the storage), the reference framework rule: strictly greater wins, NaN always wins.
extern "C" __global__ void cnn_maxpool_nhwc@S@(const @T@* x, @T@* y, int n, int ch, int h,
                                             int w, int ipad, int iwp, int iimg, int oh,
                                             int ow, int opad, int owp, int oimg, int kh,
                                             int kw, int sh, int sw, int pt, int pl,
                                             int ics, int ocs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int c = i % ch, t = i / ch, ox = t % ow;
    t /= ow;
    int oy = t % oh, img = t / oh;
    int hs = oy * sh - pt, ws = ox * sw - pl;
    float m = -CNN_INF;
    for (int yy = hs; yy < hs + kh; yy++) {
        if (yy < 0 || yy >= h) continue;
        for (int xx = ws; xx < ws + kw; xx++) {
            if (xx < 0 || xx >= w) continue;
            float v = LD(x, (long long)img * iimg + ((long long)(yy + ipad) * iwp + xx + ipad) * ics + c);
            if (v > m || v != v) m = v;
        }
    }
    ST(y, (long long)img * oimg + ((long long)(oy + opad) * owp + ox + opad) * ocs + c, m);
}

// Average pool on padded NHWC; window over the logical image (op pads),
// count_include_pad selects the divisor (k*k vs in-bounds taps). Float sum.
extern "C" __global__ void cnn_avgpool_nhwc@S@(const @T@* x, @T@* y, int n, int ch, int h,
                                             int w, int ipad, int iwp, int iimg, int oh,
                                             int ow, int opad, int owp, int oimg, int kh,
                                             int kw, int sh, int sw, int pt, int pl,
                                             int ics, int ocs, int count_include_pad) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int c = i % ch, t = i / ch, ox = t % ow;
    t /= ow;
    int oy = t % oh, img = t / oh;
    int hs = oy * sh - pt, ws = ox * sw - pl;
    float sum = 0.0f;
    int cnt = 0;
    for (int yy = hs; yy < hs + kh; yy++) {
        if (yy < 0 || yy >= h) continue;
        for (int xx = ws; xx < ws + kw; xx++) {
            if (xx < 0 || xx >= w) continue;
            sum += LD(x, (long long)img * iimg + ((long long)(yy + ipad) * iwp + xx + ipad) * ics + c);
            cnt++;
        }
    }
    int div = count_include_pad ? kh * kw : (cnt > 0 ? cnt : 1);
    ST(y, (long long)img * oimg + ((long long)(oy + opad) * owp + ox + opad) * ocs + c, sum / div);
}

// Nearest upsample by integer factors on padded NHWC (src = dst / scale, the
// floor(dst * (1/scale)) of UpSampleNearest2d.cu for integer scales).
extern "C" __global__ void cnn_upsample_nhwc@S@(const @T@* x, @T@* y, int n, int ch, int h,
                                              int w, int ipad, int iwp, int iimg, int oh,
                                              int ow, int opad, int owp, int oimg, int sh,
                                              int sw, int ics, int ocs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int c = i % ch, t = i / ch, ox = t % ow;
    t /= ow;
    int oy = t % oh, img = t / oh;
    y[(long long)img * oimg + ((long long)(oy + opad) * owp + ox + opad) * ocs + c] =
        x[(long long)img * iimg + ((long long)(oy / sh + ipad) * iwp + ox / sw + ipad) * ics + c];
}

// x * s on a padded-NHWC image, s one value per (image, channel) in a contiguous
// tensor (or a 1x1 padded-NHWC image: `simg` its image size, `s` at its pixel): a channel-attention
// gate applied without leaving NHWC. n = N*h*w*ch.
extern "C" __global__ void cnn_scale_ch_nhwc@S@(const @T@* x, const @T@* s, @T@* y, int n, int ch,
                                              int h, int w, int pad, int wp, int xcs, int ximg,
                                              int ycs, int yimg, int simg) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int c = i % ch, t = i / ch, xx = t % w;
    t /= w;
    int yy = t % h, img = t / h;
    long long pix = (long long)(yy + pad) * wp + xx + pad;
    ST(y, (long long)img * yimg + pix * ycs + c,
       LD(x, (long long)img * ximg + pix * xcs + c) * LD(s, (long long)img * simg + c));
}

// x * s + o on padded-NHWC images: a channel gate and the sum it joins in one pass (OSNet's
// aggregation gate: acc + gate(x) * x). s as in cnn_scale_ch_nhwc; o has its own channel stride
// and image size. n = N*h*w*ch.
extern "C" __global__ void cnn_gate_add_nhwc@S@(const @T@* x, const @T@* s, const @T@* o, @T@* y,
                                              int n, int ch, int h, int w, int pad, int wp,
                                              int xcs, int ximg, int ocs, int oimg, int ycs,
                                              int yimg, int simg) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int c = i % ch, t = i / ch, xx = t % w;
    t /= w;
    int yy = t % h, img = t / h;
    long long pix = (long long)(yy + pad) * wp + xx + pad;
    float v = LD(x, (long long)img * ximg + pix * xcs + c) * LD(s, (long long)img * simg + c)
            + LD(o, (long long)img * oimg + pix * ocs + c);
    ST(y, (long long)img * yimg + pix * ycs + c, v);
}

// a + b on padded-NHWC channel slices (interior only; borders stay zero).
// n = N*h*w*ch; each operand has its own channel stride and image size.
extern "C" __global__ void cnn_add_nhwc@S@(const @T@* a, const @T@* b, @T@* y, int n, int ch,
                                         int h, int w, int pad, int wp, int acs, int aimg,
                                         int bcs, int bimg, int ycs, int yimg) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int c = i % ch, t = i / ch, xx = t % w;
    t /= w;
    int yy = t % h, img = t / h;
    long long pix = (long long)(yy + pad) * wp + xx + pad;
    ST(y, (long long)img * yimg + pix * ycs + c,
       LD(a, (long long)img * aimg + pix * acs + c) + LD(b, (long long)img * bimg + pix * bcs + c));
}

// cnn_add_nhwc then an activation (ResNet's residual Add → ReLU), one pass:
// the sum rounds to storage first, as the two ops would.
extern "C" __global__ void cnn_add_act_nhwc@S@(const @T@* a, const @T@* b, @T@* y, int n, int ch,
                                             int h, int w, int pad, int wp, int acs, int aimg,
                                             int bcs, int bimg, int ycs, int yimg, int act) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int c = i % ch, t = i / ch, xx = t % w;
    t /= w;
    int yy = t % h, img = t / h;
    long long pix = (long long)(yy + pad) * wp + xx + pad;
    @T@ sum;
    ST(&sum, 0, LD(a, (long long)img * aimg + pix * acs + c) + LD(b, (long long)img * bimg + pix * bcs + c));
    ST(y, (long long)img * yimg + pix * ycs + c, cnn_act_f(LD(&sum, 0), act));
}

// Elementwise activation on the interior of a padded NHWC image (the border
// stays zero, so the result feeds a conv without a layout round trip).
extern "C" __global__ void cnn_act_nhwc@S@(const @T@* x, @T@* y, int n, int ch, int h, int w,
                                         int pad, int wp, int xcs, int ximg, int ycs, int yimg,
                                         int act) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int c = i % ch, r = i / ch, xx = r % w;
    r /= w;
    int yy = r % h, img = r / h;
    long long pix = (long long)(yy + pad) * wp + xx + pad;
    ST(y, (long long)img * yimg + pix * ycs + c, cnn_act_f(LD(x, (long long)img * ximg + pix * xcs + c), act));
}

// Padded NHWC -> contiguous NCHW (n = N*C*H*W, thread per NCHW element).
extern "C" __global__ void cnn_nhwc_to_nchw@S@(const @T@* x, @T@* y, int n, int ch, int h,
                                             int w, int pad, int wp, int img, int cs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int xx = i % w, t = i / w, yy = t % h;
    t /= h;
    int c = t % ch, b = t / ch;
    y[i] = x[(long long)b * img + ((long long)(yy + pad) * wp + xx + pad) * cs + c];
}

// Contiguous NCHW -> padded NHWC interior (border untouched). `ch` logical
// channels, `cs` stored channels (>= ch; the extra ones stay zero).
extern "C" __global__ void cnn_nchw_to_nhwc@S@(const @T@* x, @T@* y, int n, int ch, int h,
                                             int w, int pad, int wp, int img, int cs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int xx = i % w, t = i / w, yy = t % h;
    t /= h;
    int c = t % ch, b = t / ch;
    y[(long long)b * img + ((long long)(yy + pad) * wp + xx + pad) * cs + c] = x[i];
}

// Rank-4 numpy-broadcast binary op on contiguous tensors: out dims d0..d3,
// per-operand element strides (0 on broadcast axes). op: 0 add 1 sub 2 mul 3 div.
// Computed in float, rounded once (the CUDAFunctor_* opmath rule).
extern "C" __global__ void cnn_binary_bcast@S@(const @T@* a, const @T@* b, @T@* y, int n,
                                             int d1, int d2, int d3, int a0, int a1,
                                             int a2, int a3, int b0, int b1, int b2,
                                             int b3, int op) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int i3 = i % d3, t = i / d3, i2 = t % d2;
    t /= d2;
    int i1 = t % d1, i0 = t / d1;
    float va = LD(a, (long long)i0 * a0 + (long long)i1 * a1 + (long long)i2 * a2 + (long long)i3 * a3);
    float vb = LD(b, (long long)i0 * b0 + (long long)i1 * b1 + (long long)i2 * b2 + (long long)i3 * b3);
    // 0 add 1 sub 2 mul 3 div 4 pow 5 max 6 min
    float r = op == 0 ? va + vb : op == 1 ? va - vb : op == 2 ? va * vb : op == 3 ? va / vb
            : op == 4 ? powf(va, vb) : op == 5 ? fmaxf(va, vb) : fminf(va, vb);
    ST(y, i, r);
}

// Permute on contiguous tensors, rank <= 6 (leading dims padded with 1):
// out dims d0..d5; s0..s5 = input element strides of the axis that lands at
// each output position.
extern "C" __global__ void cnn_permute@S@(const @T@* x, @T@* y, int n, int d1, int d2,
                                        int d3, int d4, int d5, int s0, int s1, int s2,
                                        int s3, int s4, int s5) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int t = i;
    int i5 = t % d5; t /= d5;
    int i4 = t % d4; t /= d4;
    int i3 = t % d3; t /= d3;
    int i2 = t % d2; t /= d2;
    int i1 = t % d1, i0 = t / d1;
    y[i] = x[(long long)i0 * s0 + (long long)i1 * s1 + (long long)i2 * s2 + (long long)i3 * s3 + (long long)i4 * s4 + (long long)i5 * s5];
}

// Last-axis LayerNorm: mean, population variance, eps inside the sqrt; float
// accumulation. One thread per row (rows are short: the OCR neck's d = 120).
extern "C" __global__ void cnn_layernorm@S@(const @T@* x, const @T@* w, const @T@* b, @T@* y,
                                          int rows, int d, float eps, int has_bias) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    long long o = (long long)r * d;
    float mean = 0.0f;
    for (int i = 0; i < d; i++) mean += LD(x, o + i);
    mean /= d;
    float var = 0.0f;
    for (int i = 0; i < d; i++) { float t = LD(x, o + i) - mean; var += t * t; }
    var /= d;
    float inv = 1.0f / sqrtf(var + eps);
    for (int i = 0; i < d; i++) {
        float v = (LD(x, o + i) - mean) * inv * LD(w, i);
        if (has_bias) v += LD(b, i);
        ST(y, o + i, v);
    }
}

// Batched matmul, contiguous: C[b] = A[b] (m x k) . B[b or 0] (k x n), float
// accumulate in k order. Small (attention blocks); thread per output element.
extern "C" __global__ void cnn_matmul@S@(const @T@* a, const @T@* bm, @T@* y, int total,
                                       int m, int k, int nn, int b_batched) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int col = i % nn, t = i / nn, row = t % m, bb = t / m;
    const @T@* ar = a + ((long long)bb * m + row) * k;
    const @T@* bc = bm + (b_batched ? (long long)bb * k * nn : 0) + col;
    float acc = 0.0f;
    for (int kk = 0; kk < k; kk++) acc += LD(ar, kk) * LD(bc, (long long)kk * nn);
    ST(y, i, acc);
}

// NHWC conv epilogue over the unpadded interior of a padded image: same
// arithmetic as cnn_bias_act (sum rounded to storage, then the activation in
// float); the zero border is left untouched. One thread per element.
// n = N*oh*ow*ch; wp = padded row width in pixels; img = elements per image.
extern "C" __global__ void cnn_bias_act_nhwc@S@(@T@* x, const @T@* bias, int n, int oh,
                                              int ow, int pad, int wp, int ch, int img,
                                              int act, int has_bias, int cs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int c = i % ch, t = i / ch, opix = oh * ow;
    int p = t % opix;
    long long o = (long long)(t / opix) * img + ((long long)(p / ow + pad) * wp + p % ow + pad) * cs + c;
    if (has_bias) ST(x, o, LD(x, o) + LD(bias, c));
    if (act == CNN_ACT_FLOOR) ST(x, o, fmaxf(LD(x, o), LD(bias, ch + c)));
    else if (act != 0) ST(x, o, cnn_act_f(LD(x, o), act));
}

// Elementwise activation (ActivationSiluKernel.cu, UnarySpecialOpsKernel.cu sigmoid).
extern "C" __global__ void cnn_act@S@(const @T@* x, @T@* y, int n, int act) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    ST(y, i, cnn_act_f(LD(x, i), act));
}

// Same-shape a + b (CUDAFunctor_add; half add == float add then round, checked
// against IEEE binary16 on 4M random pairs).
extern "C" __global__ void cnn_add@S@(const @T@* a, const @T@* b, @T@* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    ST(y, i, LD(a, i) + LD(b, i));
}

// Strided copy along one axis — Concat (Shape.cu CatArrayBatchedCopy) and Split
// both reduce to it. For o < outer, a < len, k < inner:
//   dst[((o*dst_axis) + dst_off + a)*inner + k] = src[((o*src_axis) + src_off + a)*inner + k]
// n = outer*len*inner. Raw storage copy: no conversion, so it is bit-exact.
extern "C" __global__ void cnn_axis_copy@S@(const @T@* src, @T@* dst, int n, int len,
                                          int inner, int src_axis, int src_off,
                                          int dst_axis, int dst_off) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int k = i % inner;
    int t = i / inner;
    int a = t % len;
    int o = t / len;
    dst[((long long)o * dst_axis + dst_off + a) * inner + k] =
        src[((long long)o * src_axis + src_off + a) * inner + k];
}

// A strided slice of one axis (ONNX Slice with a step): dst[o][a][k] = src[o][start + a*step][k], n = outer*len*inner.
extern "C" __global__ void cnn_axis_strided@S@(const @T@* src, @T@* dst, int n, int len, int inner, int src_axis,
                                             int start, int step) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int k = i % inner;
    int t = i / inner;
    int a = t % len;
    int o = t / len;
    dst[i] = src[((long long)o * src_axis + start + (long long)a * step) * inner + k];
}

// UpSampleNearest2d.cu `upsample_nearest2d_out_frame` with the legacy
// `nearest_neighbor_compute_source_index`: src = min(floor(dst*scale), in-1),
// scale = (float)(1.0 / scale_factor) computed on the host in double.
// n = nc*h2*w2.
extern "C" __global__ void cnn_upsample_nearest@S@(const @T@* x, @T@* y, int n, int h1,
                                                 int w1, int h2, int w2,
                                                 float hs, float ws) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int ow = i % w2;
    int t = i / w2;
    int oh = t % h2;
    int nc = t / h2;
    int ih = h1 == h2 ? oh : cnn_imin((int)floorf(oh * hs), h1 - 1);
    int iw = w1 == w2 ? ow : cnn_imin((int)floorf(ow * ws), w1 - 1);
    y[i] = x[((long long)nc * h1 + ih) * w1 + iw];
}

// DilatedMaxPool2d.cu `max_pool_forward_nchw` (values only; the index mask is
// training-only). First strictly-greater element wins; NaN always wins.
// n = N*C*ph*pw.
extern "C" __global__ void cnn_maxpool@S@(const @T@* x, @T@* y, int n, int channels,
                                        int height, int width, int pooled_h,
                                        int pooled_w, int kernel_h, int kernel_w,
                                        int stride_h, int stride_w, int pad_h,
                                        int pad_w, int dilation_h, int dilation_w) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n) return;
    int pw = index % pooled_w;
    int ph = (index / pooled_w) % pooled_h;
    int c = (index / pooled_w / pooled_h) % channels;
    int nn = index / pooled_w / pooled_h / channels;
    int hstart = ph * stride_h - pad_h;
    int wstart = pw * stride_w - pad_w;
    int hend = cnn_imin(hstart + (kernel_h - 1) * dilation_h + 1, height);
    int wend = cnn_imin(wstart + (kernel_w - 1) * dilation_w + 1, width);
    while (hstart < 0) hstart += dilation_h;
    while (wstart < 0) wstart += dilation_w;
    float maxval = -CNN_INF;
    long long base = ((long long)nn * channels + c) * height * width;
    for (int h = hstart; h < hend; h += dilation_h) {
        for (int w = wstart; w < wend; w += dilation_w) {
            float val = LD(x, base + h * width + w);
            if ((val > maxval) || val != val) maxval = val;
        }
    }
    ST(y, index, maxval);
}

// SoftMax.cu `cunn_SpatialSoftMaxForward`, `blockDim.x == 1` branch: a serial
// max (init -FLT_MAX, `a < b ? b : a`), a serial Σexp(x-max) in d order, then
// exp(x-max)/sum. Bit-exact to upstream whenever upstream takes that branch:
// inner > 1 and !(min(inner,1024) <= 64 && dim >= 64). YOLO DFL (dim 16) always.
// One thread per (outer, inner) slice: n = outer*inner.
extern "C" __global__ void cnn_softmax@S@(const @T@* x, @T@* y, int n, int dim, int inner) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n) return;
    long long off = (long long)(s / inner) * inner * dim + s % inner;
    float mx = -CNN_FLT_MAX;
    for (int d = 0; d < dim; d++) {
        float v = LD(x, off + (long long)d * inner);
        mx = mx < v ? v : mx;
    }
    float sum = 0.0f;
    for (int d = 0; d < dim; d++) sum += expf(LD(x, off + (long long)d * inner) - mx);
    for (int d = 0; d < dim; d++)
        ST(y, off + (long long)d * inner, expf(LD(x, off + (long long)d * inner) - mx) / sum);
}

// GridSampler.cu `grid_sampler_2d_kernel` — bilinear, zeros padding,
// align_corners = false (DETR deformable attention). One thread per output
// point (b, oy, ox), looping over channels as upstream does; grid math and the
// four-corner accumulation in float, corners outside the image skipped.
// x (N,C,H,W), grid (N,Ho,Wo,2) as (x, y) in [-1, 1], y (N,C,Ho,Wo); n = N*Ho*Wo.
extern "C" __global__ void cnn_grid_sample@S@(const @T@* x, const @T@* grid, @T@* y, int n,
                                            int C, int H, int W, int Ho, int Wo) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int ox = i % Wo, t = i / Wo, oy = t % Ho, b = t / Ho;
    float ix = ((LD(grid, 2L * i) + 1.0f) * W - 1.0f) / 2.0f;
    float iy = ((LD(grid, 2L * i + 1) + 1.0f) * H - 1.0f) / 2.0f;
    float fx = floorf(ix), fy = floorf(iy);
    int x0 = (int)fx, y0 = (int)fy, x1 = x0 + 1, y1 = y0 + 1;
    float nw = (x1 - ix) * (y1 - iy), ne = (ix - x0) * (y1 - iy);
    float sw = (x1 - ix) * (iy - y0), se = (ix - x0) * (iy - y0);
    bool vx0 = x0 >= 0 && x0 < W, vx1 = x1 >= 0 && x1 < W, vy0 = y0 >= 0 && y0 < H, vy1 = y1 >= 0 && y1 < H;
    long long plane = (long long)H * W, oplane = (long long)Ho * Wo;
    const @T@* xp = x + (long long)b * C * plane;
    @T@* yp = y + (long long)b * C * oplane + (long long)oy * Wo + ox;
    for (int c = 0; c < C; c++, xp += plane, yp += oplane) {
        float acc = 0.0f;
        if (vx0 && vy0) acc += LD(xp, (long long)y0 * W + x0) * nw;
        if (vx1 && vy0) acc += LD(xp, (long long)y0 * W + x1) * ne;
        if (vx0 && vy1) acc += LD(xp, (long long)y1 * W + x0) * sw;
        if (vx1 && vy1) acc += LD(xp, (long long)y1 * W + x1) * se;
        ST(yp, 0, acc);
    }
}

// Deformable convolution (the reference vision library `deform_conv2d`, ONNX `DeformConv`, group 1), one thread an output value:
// for every kernel point the bilinear sample of the input at the point moved by its (dy, dx) offset (zero outside
// the image, a corner outside it counts zero), times its mask value, times the weight; summed in float over the
// offset groups' channels and the kernel's points, plus the bias. x (N,C,H,W), off (N,G*2*K,Ho,Wo), mask (N,G*K,Ho,Wo)
// (read only when has_mask), w (Co,C,kh,kw), bias (Co), y (N,Co,Ho,Wo); K = kh*kw; n = N*Co*Ho*Wo.
extern "C" __global__ void cnn_deform_conv@S@(const @T@* x, const @T@* off, const @T@* mask, const @T@* w, const @T@* bias,
                                            @T@* y, int n, int C, int H, int W, int Co, int kh, int kw, int Ho, int Wo,
                                            int sh, int sw, int ph, int pw, int dh, int dw, int G, int has_mask) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int ox = i % Wo, t = i / Wo, oy = t % Ho;
    t /= Ho;
    int co = t % Co, b = t / Co;
    int K = kh * kw, cg = C / G;
    long long plane = (long long)H * W, oplane = (long long)Ho * Wo;
    float acc = LD(bias, co);
    for (int g = 0; g < G; g++) {
        for (int p = 0; p < K; p++) {
            long long oc = ((long long)b * G * 2 * K + g * 2 * K + 2 * p) * oplane + (long long)oy * Wo + ox;
            float dy = LD(off, oc), dx = LD(off, oc + oplane);
            float m = has_mask ? LD(mask, ((long long)b * G * K + g * K + p) * oplane + (long long)oy * Wo + ox) : 1.0f;
            float yy = (float)(oy * sh + (p / kw) * dh - ph) + dy, xx = (float)(ox * sw + (p % kw) * dw - pw) + dx;
            if (!(yy > -1.0f && yy < (float)H && xx > -1.0f && xx < (float)W)) continue;
            float fy = floorf(yy), fx = floorf(xx);
            int y0 = (int)fy, x0 = (int)fx, y1 = y0 + 1, x1 = x0 + 1;
            float ly = yy - fy, lx = xx - fx, hy = 1.0f - ly, hx = 1.0f - lx;
            bool vy0 = y0 >= 0, vy1 = y1 < H, vx0 = x0 >= 0, vx1 = x1 < W;
            for (int ch = g * cg; ch < (g + 1) * cg; ch++) {
                const @T@* xp = x + ((long long)b * C + ch) * plane;
                float v = 0.0f;
                if (vy0 && vx0) v += hy * hx * LD(xp, (long long)y0 * W + x0);
                if (vy0 && vx1) v += hy * lx * LD(xp, (long long)y0 * W + x1);
                if (vy1 && vx0) v += ly * hx * LD(xp, (long long)y1 * W + x0);
                if (vy1 && vx1) v += ly * lx * LD(xp, (long long)y1 * W + x1);
                acc += LD(w, ((long long)co * C + ch) * K + p) * v * m;
            }
        }
    }
    ST(y, i, acc);
}

// y = x·s + t (fused scalar Mul/Add: HGNetV2's learnable affine block), in
// float, rounded once. The NHWC form writes interior pixels only, so the zero
// border the next conv reads stays zero; indexing as cnn_add_nhwc.
extern "C" __global__ void cnn_scale_shift_nhwc@S@(const @T@* x, @T@* y, int n, int ch, int h,
                                                 int w, int pad, int wp, int xcs, int ximg,
                                                 int ycs, int yimg, float s, float t) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int c = i % ch, r = i / ch, xx = r % w;
    r /= w;
    int yy = r % h, img = r / h;
    long long pix = (long long)(yy + pad) * wp + xx + pad;
    ST(y, (long long)img * yimg + pix * ycs + c, LD(x, (long long)img * ximg + pix * xcs + c) * s + t);
}

extern "C" __global__ void cnn_scale_shift@S@(const @T@* x, @T@* y, int n, float s, float t) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    ST(y, i, LD(x, i) * s + t);
}

// ONNX Pad, constant mode, spatial axes of NCHW (the HGNetV2 stem's
// F.pad): y (N,C,Ho,Wo) = value outside, x shifted by (top, left) inside.
// n = N*C*Ho*Wo.
extern "C" __global__ void cnn_pad4@S@(const @T@* x, @T@* y, int n, int H, int W, int Ho,
                                     int Wo, int top, int left, float value) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int ox = i % Wo, t = i / Wo, oy = t % Ho, p = t / Ho;
    int ix = ox - left, iy = oy - top;
    if (ix >= 0 && ix < W && iy >= 0 && iy < H) y[i] = x[((long long)p * H + iy) * W + ix];
    else ST(y, i, value);
}

// ReduceSum / ReduceMax / ReduceMean over a contiguous trailing block of `len`
// elements, float accumulation in index order. kind: 0 sum, 1 max, 2 mean.
extern "C" __global__ void cnn_reduce_last@S@(const @T@* x, @T@* y, int rows, int len, int kind) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const @T@* p = x + (long long)r * len;
    // kind: 0 sum, 1 max, 2 mean, 3 sqrt(sum of squares) — the L2 norm, accumulated in f32
    float acc = kind == 1 ? -CNN_INF : 0.0f;
    for (int i = 0; i < len; i++) {
        float v = LD(p, i);
        acc = kind == 1 ? (v > acc ? v : acc) : kind == 3 ? acc + v * v : acc + v;
    }
    if (kind == 2) acc /= len;
    if (kind == 3) acc = sqrtf(acc);
    ST(y, r, acc);
}

// TopK by radix select, one 256-thread block per row: stage the row in shared
// memory, find the exact k-th largest value by 32 passes over its order-preserving
// bit pattern (a block-wide count per bit), then give the elements at or above it
// rank = #(greater) + #(equal with a lower index) — ONNX TopK's order (largest
// first, ties to the lower index), identical on every backend. Rows longer than
// the staging buffer read global memory. Launched with n = rows * 256 (one block
// per row).
#define CNN_TOPK_SMEM 10240
#define CNN_TOPK_MAXK 512
#define CNN_TOPK_SELECT(SRC, LEN, K, KTH)                                              \
    {                                                                                  \
        __shared__ int cnt_;                                                           \
        unsigned prefix_ = 0;                                                          \
        for (int bit_ = 31; bit_ >= 0; bit_--) {                                       \
            unsigned cand_ = prefix_ | (1u << bit_);                                   \
            if (threadIdx.x == 0) cnt_ = 0;                                            \
            __syncthreads();                                                           \
            int c_ = 0;                                                                \
            for (int q_ = threadIdx.x; q_ < (LEN); q_ += blockDim.x)                   \
                c_ += cnn_order_key(LD(SRC, q_)) >= cand_;                             \
            for (int m_ = 16; m_; m_ >>= 1) c_ += __shfl_xor_sync(0xffffffffu, c_, m_); \
            if ((threadIdx.x & 31) == 0 && c_) atomicAdd(&cnt_, c_);                   \
            __syncthreads();                                                           \
            if (cnt_ >= (K)) prefix_ = cand_;                                          \
            __syncthreads();                                                           \
        }                                                                              \
        KTH = prefix_;                                                                 \
    }

// After the select (KTH = the k-th largest key): elements above it (fewer than k)
// are compacted into shared memory and ranked among themselves. Ties at KTH need
// no ranking; their rank is #(above) + #(tied before them), from a block-wide
// prefix count over contiguous chunks, so the lowest indices win (ONNX).
// EMIT(j, rank) stores.
#define CNN_TOPK_EMIT(SRC, LEN, K, KTH, EMIT)                                          \
    {                                                                                  \
        __shared__ int above_;                                                         \
        __shared__ int pre_[256];                                                      \
        __shared__ float cv_[CNN_TOPK_MAXK];                                           \
        __shared__ int ci_[CNN_TOPK_MAXK];                                             \
        if (threadIdx.x == 0) above_ = 0;                                              \
        __syncthreads();                                                               \
        for (int j_ = threadIdx.x; j_ < (LEN); j_ += blockDim.x) {                     \
            float v_ = LD(SRC, j_);                                                    \
            if (cnn_order_key(v_) <= (KTH)) continue;                                  \
            int at_ = atomicAdd(&above_, 1);                                           \
            cv_[at_] = v_;                                                             \
            ci_[at_] = j_;                                                             \
        }                                                                              \
        __syncthreads();                                                               \
        for (int e_ = threadIdx.x; e_ < above_; e_ += blockDim.x) {                    \
            float v_ = cv_[e_];                                                        \
            int j_ = ci_[e_], rank = 0;                                                \
            for (int q_ = 0; q_ < above_; q_++) {                                      \
                float u_ = cv_[q_];                                                    \
                rank += (u_ > v_) || (u_ == v_ && ci_[q_] < j_);                       \
            }                                                                          \
            int j = j_;                                                                \
            EMIT;                                                                      \
        }                                                                              \
        int chunk_ = ((LEN) + blockDim.x - 1) / blockDim.x;                            \
        int lo_ = threadIdx.x * chunk_, hi_ = min(lo_ + chunk_, (LEN));                \
        int t_ = 0;                                                                    \
        for (int q_ = lo_; q_ < hi_; q_++) t_ += cnn_order_key(LD(SRC, q_)) == (KTH);  \
        pre_[threadIdx.x] = t_;                                                        \
        __syncthreads();                                                               \
        if (threadIdx.x == 0) {                                                        \
            int acc_ = 0;                                                              \
            for (int i_ = 0; i_ < blockDim.x; i_++) { int c_ = pre_[i_]; pre_[i_] = acc_; acc_ += c_; } \
        }                                                                              \
        __syncthreads();                                                               \
        int pos_ = pre_[threadIdx.x];                                                  \
        for (int q_ = lo_; q_ < hi_ && above_ + pos_ < (K); q_++) {                    \
            if (cnn_order_key(LD(SRC, q_)) != (KTH)) continue;                         \
            int j = q_, rank = above_ + pos_++;                                        \
            EMIT;                                                                      \
        }                                                                              \
    }

extern "C" __global__ void cnn_topk_small@S@(const @T@* x, @T@* y, int len, int k, int rows) {
    // short rows: a thread each, k passes of "the largest after the one before", by the
    // same key and the same lower-index-first tie rule as cnn_topk_last
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const @T@* p = x + (long long)r * len;
    unsigned before = 0;
    int at = -1;
    for (int rank = 0; rank < k; rank++) {
        unsigned best = 0;
        int j = -1;
        for (int q = 0; q < len; q++) {
            unsigned key = cnn_order_key(LD(p, q));
            if (rank > 0 && (key > before || (key == before && q <= at))) continue;
            if (j < 0 || key > best) { best = key; j = q; }
        }
        before = best;
        at = j;
        y[(long long)r * k + rank] = p[j];
    }
}

extern "C" __global__ void cnn_topk_last@S@(const @T@* x, @T@* y, int len, int k) {
    __shared__ @T@ row[CNN_TOPK_SMEM];
    int r = blockIdx.x;
    const @T@* p = x + (long long)r * len;
    bool staged = len <= CNN_TOPK_SMEM;
    if (staged) {
        for (int q = threadIdx.x; q < len; q += blockDim.x) row[q] = p[q];
        __syncthreads();
    }
    const @T@* src = staged ? row : p;
    unsigned kth;
    CNN_TOPK_SELECT(src, len, k, kth);
    CNN_TOPK_EMIT(src, len, k, kth, y[(long long)r * k + rank] = p[j]);
}

// TopK → GatherElements fused (DETR query selection): row j of data (B,N,C)
// goes to position rank(j) of y (B,k,C) for the k largest scores (B,N), found
// as in cnn_topk_last. The indices never leave the block; rows copied raw.
// n = B * 256 (a block per batch row).
extern "C" __global__ void cnn_topk_gather@S@(const @T@* scores, const @T@* data, @T@* y, int N,
                                            int C, int k) {
    __shared__ @T@ row[CNN_TOPK_SMEM];
    int b = blockIdx.x;
    const @T@* s = scores + (long long)b * N;
    bool staged = N <= CNN_TOPK_SMEM;
    if (staged) {
        for (int q = threadIdx.x; q < N; q += blockDim.x) row[q] = s[q];
        __syncthreads();
    }
    const @T@* src = staged ? row : s;
    unsigned kth;
    CNN_TOPK_SELECT(src, N, k, kth);
    CNN_TOPK_EMIT(src, N, k, kth, {
        const @T@* from = data + ((long long)b * N + j) * C;
        @T@* dst = y + ((long long)b * k + rank) * C;
        for (int c = 0; c < C; c++) dst[c] = from[c];
    });
}

// Last-axis LayerNorm, a warp per row: lanes stride the row (coalesced),
// shuffle reductions for the mean and then the population variance, eps
// inside the sqrt, float accumulation — the same maths as cnn_layernorm.
// n = rows * 32.
extern "C" __global__ void cnn_layernorm_warp@S@(const @T@* x, const @T@* w, const @T@* b, @T@* y,
                                               int n, int d, float eps, int has_bias) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    int lane = t & 31;
    long long o = (long long)(t >> 5) * d;
    float sum = 0.0f;
    for (int i = lane; i < d; i += 32) sum += LD(x, o + i);
    for (int m = 16; m; m >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, m);
    float mean = sum / d, var = 0.0f;
    for (int i = lane; i < d; i += 32) { float u = LD(x, o + i) - mean; var += u * u; }
    for (int m = 16; m; m >>= 1) var += __shfl_xor_sync(0xffffffffu, var, m);
    float inv = 1.0f / sqrtf(var / d + eps);
    for (int i = lane; i < d; i += 32) {
        float v = (LD(x, o + i) - mean) * inv * LD(w, i);
        if (has_bias) v += LD(b, i);
        ST(y, o + i, v);
    }
}

// Softmax over contiguous rows (the last axis: attention), a warp per row:
// max, then the sum of exp, then the quotient, as cnn_softmax. n = rows * 32.
extern "C" __global__ void cnn_softmax_rows@S@(const @T@* x, @T@* y, int n, int d) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    int lane = t & 31;
    long long o = (long long)(t >> 5) * d;
    float mx = -CNN_FLT_MAX;
    for (int i = lane; i < d; i += 32) mx = fmaxf(mx, LD(x, o + i));
    for (int m = 16; m; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
    float sum = 0.0f;
    for (int i = lane; i < d; i += 32) sum += expf(LD(x, o + i) - mx);
    for (int m = 16; m; m >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, m);
    for (int i = lane; i < d; i += 32) ST(y, o + i, expf(LD(x, o + i) - mx) / sum);
}

// DepthwiseConv2d.cu `conv_depthwise2d_forward_kernel`: float accumulator
// seeded with the bias, kH-then-kW order, out-of-bounds taps skipped.
// n = N*outC*oh*ow; `has_bias == 0` ignores `bias` (bind any buffer).
extern "C" __global__ void cnn_dwconv@S@(const @T@* input, const @T@* weight,
                                       const @T@* bias, @T@* output, int n,
                                       int out_ch, int mult, int in_w, int in_h,
                                       int out_w, int out_h, int kw, int kh,
                                       int stride_w, int stride_h, int pad_w,
                                       int pad_h, int dil_w, int dil_h,
                                       int has_bias) {
    int li = blockIdx.x * blockDim.x + threadIdx.x;
    if (li >= n) return;
    int t1 = li / out_w;
    int w = li - t1 * out_w;
    int t2 = t1 / out_h;
    int h = t1 - t2 * out_h;
    t1 = t2;
    t2 = t1 / out_ch;
    int c = t1 - t2 * out_ch;
    int nn = t2;
    int in_c = c, in_chs = out_ch;
    if (mult != 1) { in_c /= mult; in_chs /= mult; }
    int woff = c * kh * kw;
    float value = has_bias ? LD(bias, c) : 0.0f;
    long long off0 = ((long long)nn * in_chs + in_c) * in_h * in_w;
    for (int y = 0; y < kh; ++y) {
        for (int z = 0; z < kw; ++z) {
            int hi = -pad_h + h * stride_h + y * dil_h;
            int wi = -pad_w + w * stride_w + z * dil_w;
            if ((hi >= 0) && (hi < in_h) && (wi >= 0) && (wi < in_w)) {
                long long off = off0 + hi * in_w + wi;
                value += (LD(weight, woff + y * kw + z) * LD(input, off));
            }
        }
    }
    ST(output, li, value);
}
"#;

/// fp16-only entries (the tensor-core `mma` instruction is f16 in / f32 out).
/// Emitted once, after the per-precision copies. Host-side planning lives in
/// `crate::conv` (weight packing, tile tables, launch geometry).
pub const BODY_F16: &str = r#"
// Tiled tensor-core implicit GEMM for stride/pad-any convolutions, groups 1,
// on (padded) NHWC: Y[m][n] = sum_k X[m][k] W[n][k], m = output pixels,
// n = output channels, k = tap * cin + ic (tap = ky * kw + kx).
// Block 128 x BN (BN 128 / 64 / 32: cnn_igemm_f16 / cnn_igemm64_f16 /
// cnn_igemm32_f16), k step 32, 2-stage cp.async pipeline (16-byte copies with
// zero-fill past M / N / K), 8 warps in a 4 (m) x 2 (n) grid, 32 x BN/2 per warp;
// A and B fragments by ldmatrix (row padding 40 halves: conflict-free).
// xoff: per-pixel patch origin inside one padded input image; toff[tap]: offset
// of a tap from the origin (ky*wp+kx)*cs; yoff: per-pixel output offset; row
// m = image * opix + pixel, images iimg/oimg apart. W is [npad x kpad] f16
// row-major, zero-padded. Needs cin, kpad and every offset a multiple of 8 (so a
// 16-byte copy never straddles a tap); half2 output stores need even offsets.
// Epilogue as cnn_bias_act_nhwc: the conv sum is rounded to f16, then bias
// (rounded), then act. grid = (ceil(M/128), ceil(N/BN)), block = 256.
#define G1_BK 32
// BK: values of K a step covers, 32 (the generic kernels) or 64; rows of shared memory
// are padded by 8 halves (conflict-free ldmatrix). A step makes the same mmas in the same
// order per accumulator whatever BK is, so the bytes do not depend on it.
// MW: m16 rows of the tile a warp covers, 2, or 1 (twice the warps, so twice the threads,
// for a tile of few rows). The mmas an accumulator sees are the same ones in the same order.
// H: the running sums are kept in f16 (mma ...f16.f16.f16.f16: twice the tensor-core rate,
// less precise, other bytes) instead of f32.
template <int BM, int BN, int ST, int BK = G1_BK, int MW = 2, bool H = false>
__device__ __forceinline__ void cnn_igemm_body(const __half* x, const __half* w,
    __half* y, const int* xoff, const int* yoff, const int* toff, const __half* bias, int M, int N,
    int K, int kpad, int opix, int iimg, int oimg, int cin, int ntaps, int act, int has_bias) {
    constexpr int NI = BN / 16;  // n8 fragments per warp (warp covers 32 x BN/2)
    constexpr int SROW = BK + 8, SG = BK / 8;  // shared row; 16-byte copies per row
    constexpr int WM = BM / (MW * 16), T = WM * 64;  // warps across m (two across n); threads
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, R = lane >> 2, Q = lane & 3;
    // The grid steps along n fastest where there are more rows than columns (`igemm_grid`):
    // blocks then running side by side share their rows of x, which is read from DRAM once
    // instead of once for each column tile where it does not fit L2.
    bool nfirst = M > N && (M + BM - 1) / BM <= 65535;
    int m0 = (nfirst ? blockIdx.y : blockIdx.x) * BM, n0 = (nfirst ? blockIdx.x : blockIdx.y) * BN;
    int wm = warp % WM, wn = warp / WM;
    extern __shared__ __align__(16) __half smem_g[];  // ST * (BM + BN) * SROW halves
    __half* sAbase = smem_g;                     // ST stages of A
    __half* sBbase = smem_g + ST * BM * SROW; // ST stages of B
    __shared__ int sXo[BM];
    __shared__ int sTo[64];
    if (tid < ntaps) sTo[tid] = toff[tid];
    for (int i = tid; i < BM; i += T) {
        int m = m0 + i;
        sXo[i] = m < M ? (m / opix) * iimg + xoff[m % opix] : -1;
    }
    __syncthreads();
    const int sTo0 = sTo[0];
    float acc[MW][NI][4];
    unsigned hac[MW][NI][2];  // the f16 sums, two to a register (only one of the two is live)
    #pragma unroll
    for (int a = 0; a < MW; a++)
        #pragma unroll
        for (int b = 0; b < NI; b++)
            #pragma unroll
            for (int c = 0; c < 4; c++) { acc[a][b][c] = 0.f; if (c < 2) hac[a][b][c] = 0u; }
    int nk = (K + BK - 1) / BK;
    // stage loader: 16-byte copies, SG per row (A rows then B rows). Everything about
    // a thread's copies that no K step changes (row, source base, destination, size) is
    // worked out once: recomputed each step it was a serial chain longer than the math.
    constexpr int NC = (BM * SG + BN * SG + T - 1) / T;
    __builtin_assume(tid >= 0 && tid < T);
    const int seg = tid & (SG - 1);
    const __half* rsrc[NC]; unsigned rdst[NC]; int rbytes[NC]; bool rA[NC], rOn[NC];
    #pragma unroll
    for (int it = 0; it < NC; it++) {
        int idx = tid + it * T;
        rOn[it] = idx < BM * SG + BN * SG;
        bool isB = idx >= BM * SG; rA[it] = !isB;
        int j = isB ? idx - BM * SG : idx, r = j / SG;
        rsrc[it] = x; rdst[it] = 0; rbytes[it] = 0;
        if (!rOn[it]) continue;
        if (!isB) {
            int xo = sXo[r];
            rbytes[it] = xo >= 0 ? 16 : 0;
            rsrc[it] = x + (xo >= 0 ? xo : 0);
            rdst[it] = (unsigned)__cvta_generic_to_shared(sAbase + r * SROW + seg * 8);
        } else {
            rbytes[it] = (n0 + r < N) ? 16 : 0;
            rsrc[it] = w + (rbytes[it] ? (long long)(n0 + r) * kpad + seg * 8 : 0);
            rdst[it] = (unsigned)__cvta_generic_to_shared(sBbase + r * SROW + seg * 8);
        }
    }
    #define LOAD(stage, k0) do { \
        int kk = (k0) + seg * 8; \
        int koff; \
        if (ntaps == 1) { koff = kk < K ? sTo0 + kk : 0; } \
        else { int tap = kk / cin; koff = kk < K ? sTo[tap] + (kk - tap * cin) : 0; } \
        _Pragma("unroll") \
        for (int it = 0; it < NC; it++) { \
            if (rOn[it]) { \
            const __half* src = rsrc[it] + (rA[it] ? koff : (k0)); \
            int bytes = (rA[it] ? kk >= K : (BK > 32 && kk >= kpad)) ? 0 : rbytes[it]; \
            unsigned dst = rdst[it] + (stage) * (rA[it] ? BM * SROW * 2 : BN * SROW * 2); \
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(bytes)); \
            } \
        } \
        asm volatile("cp.async.commit_group;\n" ::); \
    } while (0)
    // The epilogue's table reads. Issued ahead of the K loop, which then hides their
    // latency; on 128 channels the registers they would hold through it cost more.
    constexpr bool EARLY = BN <= 64;
    bool erow[MW][2]; int epix[MW][2];
    __half ebias[NI][2], efloor[NI][2];
    #define EPILOGUE_READS() do { \
        _Pragma("unroll") \
        for (int mi = 0; mi < MW; mi++) \
            _Pragma("unroll") \
            for (int hh = 0; hh < 2; hh++) { \
                int m = m0 + wm * MW * 16 + mi * 16 + hh * 8 + R; \
                erow[mi][hh] = m < M; \
                epix[mi][hh] = m < M ? yoff[m % opix] : 0; \
            } \
        _Pragma("unroll") \
        for (int ni = 0; ni < NI; ni++) { \
            int n = n0 + wn * NI * 8 + ni * 8 + 2 * Q; \
            _Pragma("unroll") \
            for (int c = 0; c < 2; c++) { \
                ebias[ni][c] = has_bias && n + c < N ? bias[n + c] : __float2half(0.f); \
                efloor[ni][c] = act == CNN_ACT_FLOOR && n + c < N ? bias[N + n + c] : __float2half(0.f); \
            } \
        } \
    } while (0)
    if (EARLY) EPILOGUE_READS();
    // prologue: ST-1 stages in flight (empty groups keep the count uniform)
    #pragma unroll
    for (int s = 0; s < ST - 1; s++) {
        if (s < nk) { LOAD(s, s * BK); } else { asm volatile("cp.async.commit_group;\n" ::); }
    }
    int cur = 0;  // the stage this step reads (kt % ST, kept without the division)
    for (int kt = 0; kt < nk; kt++) {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(ST - 2));
        __syncthreads();
        // refill the stage consumed last iteration
        int nx = kt + ST - 1;
        if (nx < nk) { LOAD(cur == 0 ? ST - 1 : cur - 1, nx * BK); } else { asm volatile("cp.async.commit_group;\n" ::); }
        const __half* A = sAbase + cur * (BM * SROW);
        const __half* B = sBbase + cur * (BN * SROW);
        // all of the step's fragments first, then the mmas, in the same order per accumulator
        {
            unsigned a[BK / 16][MW][4], b[BK / 16][NI][2];
            #pragma unroll
            for (int q = 0; q < BK / 16; q++) {
                const int ks = q * 16;
                #pragma unroll
                for (int mi = 0; mi < MW; mi++) {
                    const __half* ap = A + (wm * MW * 16 + mi * 16 + (lane & 15)) * SROW + ks + (lane >> 4) * 8;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(a[q][mi][0]), "=r"(a[q][mi][1]), "=r"(a[q][mi][2]), "=r"(a[q][mi][3]) : "l"(ap));
                }
                #pragma unroll
                for (int ni = 0; ni < NI; ni += 2) {
                    const __half* bp = B + (wn * NI * 8 + ni * 8 + (lane >> 4) * 8 + (lane & 7)) * SROW
                        + ks + ((lane >> 3) & 1) * 8;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(b[q][ni][0]), "=r"(b[q][ni][1]), "=r"(b[q][ni + 1][0]), "=r"(b[q][ni + 1][1]) : "l"(bp));
                }
            }
            #pragma unroll
            for (int q = 0; q < BK / 16; q++)
            #pragma unroll
            for (int mi = 0; mi < MW; mi++)
                #pragma unroll
                for (int ni = 0; ni < NI; ni++)
                {
                    if (H) {
                        asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                            : "+r"(hac[mi][ni][0]), "+r"(hac[mi][ni][1])
                            : "r"(a[q][mi][0]), "r"(a[q][mi][1]), "r"(a[q][mi][2]), "r"(a[q][mi][3]), "r"(b[q][ni][0]), "r"(b[q][ni][1]));
                    } else {
                        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                            : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]), "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                            : "r"(a[q][mi][0]), "r"(a[q][mi][1]), "r"(a[q][mi][2]), "r"(a[q][mi][3]), "r"(b[q][ni][0]), "r"(b[q][ni][1]));
                    }
                }
        }
        cur = cur + 1 == ST ? 0 : cur + 1;
    }
    #undef LOAD
    if (!EARLY) EPILOGUE_READS();
    #undef EPILOGUE_READS
    // C reg l: row (pixel) (l/2)*8 + R, col (output) 2Q + l%2 -> half2 stores (the f16 sums
    // are those pairs already: register l/2)
    #pragma unroll
    for (int mi = 0; mi < MW; mi++)
        #pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            if (!erow[mi][hh]) continue;
            int m = m0 + wm * MW * 16 + mi * 16 + hh * 8 + R;
            long long yo = (long long)(m / opix) * oimg + epix[mi][hh];
            #pragma unroll
            for (int ni = 0; ni < NI; ni++) {
                int n = n0 + wn * NI * 8 + ni * 8 + 2 * Q;
                if (n >= N) continue;
                float v0, v1;
                if (H) {
                    __half2 sum = *reinterpret_cast<const __half2*>(&hac[mi][ni][hh]);
                    v0 = __low2float(sum);
                    v1 = __high2float(sum);
                } else {
                    v0 = __half2float(__float2half(acc[mi][ni][hh * 2]));
                    v1 = __half2float(__float2half(acc[mi][ni][hh * 2 + 1]));
                }
                if (has_bias) {
                    v0 = __half2float(__float2half(v0 + __half2float(ebias[ni][0])));
                    if (n + 1 < N) v1 = __half2float(__float2half(v1 + __half2float(ebias[ni][1])));
                }
                if (act == CNN_ACT_FLOOR) {
                    v0 = fmaxf(v0, __half2float(efloor[ni][0]));
                    if (n + 1 < N) v1 = fmaxf(v1, __half2float(efloor[ni][1]));
                } else if (act != 0) { v0 = cnn_act_f(v0, act); v1 = cnn_act_f(v1, act); }
                if (n + 1 < N) {
                    *(__half2*)(y + yo + n) = __floats2half2_rn(v0, v1);
                } else {
                    y[yo + n] = __float2half(v0);
                }
            }
        }
}
// The other activations, one copy: unrolled over a thread's 8 values the whole switch of cnn_act_f was
// inlined eight times in the generic kernel, which is more code than its loop should have to fetch.
__device__ __noinline__ float cnn_act_slow(float v, int act) { return cnn_act_f(v, act); }
// The conv as a vendor library's own kernels shape it (an sm80 xmma kernel, tile 256x128x32, 3 stages, 2x4 warps):
// a 256 x 128 x 32 block, 3 stages of cp.async, 8 warps of 64 x 64, shared rows of 64 bytes with the
// 16-byte chunks swizzled (chunk ^ ((row >> 1) & 3)): no padding and no bank conflicts, on the copies
// and on ldmatrix. The fragments of the next k16 step are loaded before the mmas of this one; the copies
// are branch-free (a zero size fills what lies past M, N or K). Arguments and epilogue as cnn_igemm_body;
// H: sums in f16 (twice the tensor-core rate on this card), as cnn_igemm_body. 256 threads.
template <bool H, bool MT>
__device__ __forceinline__ void cnn_igemm_tn_impl(const __half* x, const __half* w,
    __half* y, const int* xoff, const int* yoff, const int* toff, const __half* bias, int M, int N,
    int K, int kpad, int opix, int iimg, int oimg, int cin, int ntaps, int act, int has_bias) {
    constexpr int BM = 256, BN = 128, ST = 3, BK = 32, MI = 4, NI = 8;
    constexpr int AS = BM * 64, BS = BN * 64;
#ifdef OJAS_TN_SPLITK
    // split along K: block z of the grid sums its own K columns of x and w (K here is one part's) into its own
    // M x N f32 result, the bias in part 0 only; the parts are added by another kernel
    x += (long long)blockIdx.z * K;
    w += (long long)blockIdx.z * K;
    y = (__half*)((float*)y + (long long)blockIdx.z * M * N);
    has_bias = has_bias && blockIdx.z == 0;
#endif
    extern __shared__ __align__(128) unsigned char smem_t[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(smem_t);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wm = warp & 3, wn = warp >> 2;
    bool nfirst = M > N && (M + BM - 1) / BM <= 65535;
    const int m0 = (nfirst ? blockIdx.y : blockIdx.x) * BM, n0 = (nfirst ? blockIdx.x : blockIdx.y) * BN;
    const int ch = tid & 3, rr = tid >> 2;
    // rows of x: dense (a 1x1 conv over contiguous pixels: row m starts at m * cin) needs no table, whose
    // loads would sit in front of the first copy of every block; one block to a multiprocessor leaves
    // nothing to overlap them with
    const bool dense = !MT && iimg == opix * cin;
    const __half* asrc[4]; bool aval[4]; unsigned adst[4];
    #pragma unroll
    for (int it = 0; it < 4; it++) {
        int r = rr + it * 64, m = m0 + r;
        aval[it] = m < M;
        long long ro = !aval[it] ? 0 : dense ? (long long)m * cin : (long long)(m / opix) * iimg + xoff[m % opix];
        asrc[it] = x + ro + ch * 8;
        adst[it] = sbase + r * 64 + ((ch ^ ((r >> 1) & 3)) << 4);
    }
    const __half* bsrc[2]; int bbytes[2]; unsigned bdst[2];
    #pragma unroll
    for (int it = 0; it < 2; it++) {
        int r = rr + it * 64, n = n0 + r;
        bbytes[it] = n < N ? 16 : 0;
        bsrc[it] = w + (long long)(n < N ? n : 0) * kpad + ch * 8;
        bdst[it] = sbase + ST * AS + r * 64 + ((ch ^ ((r >> 1) & 3)) << 4);
    }
    // the source of a copy is asrc (row and this thread's 8 values) plus koff, the offset of k0 in the row
    #define TN_LOAD(stage, k0) do { \
        int kk = (k0) + ch * 8, koff = (k0), abytes = kk < K ? 16 : 0; \
        if (MT) { int tap = kk / cin; koff = toff[tap] + (k0) - tap * cin; } \
        _Pragma("unroll") \
        for (int it = 0; it < 4; it++) \
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(adst[it] + (stage) * AS), "l"(asrc[it] + koff), "r"(aval[it] ? abytes : 0)); \
        _Pragma("unroll") \
        for (int it = 0; it < 2; it++) \
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(bdst[it] + (stage) * BS), "l"(bsrc[it] + (k0)), "r"(bbytes[it])); \
        asm volatile("cp.async.commit_group;\n" ::); \
    } while (0)
    float acc[MI][NI][4];
    unsigned hac[MI][NI][2];
    #pragma unroll
    for (int a = 0; a < MI; a++)
        #pragma unroll
        for (int b = 0; b < NI; b++) {
            #pragma unroll
            for (int c = 0; c < 4; c++) acc[a][b][c] = 0.f;
            hac[a][b][0] = 0u; hac[a][b][1] = 0u;
        }
    const int nk = (K + BK - 1) / BK;
#if defined(OJAS_TN_MATMUL) || defined(OJAS_TN_BLOCKS)
    // a matrix's K is long, and one running half sum over it loses too much: sums of 128
    // inputs are added into a second one (OJAS_TN_BLOCKS: the same for an f16 result)
    unsigned big[MI][NI][2];
    #pragma unroll
    for (int a = 0; a < MI; a++)
        #pragma unroll
        for (int b = 0; b < NI; b++) { big[a][b][0] = 0u; big[a][b][1] = 0u; }
#endif
    #pragma unroll
    for (int s = 0; s < ST - 1; s++) { if (s < nk) { TN_LOAD(s, s * BK); } else { asm volatile("cp.async.commit_group;\n" ::); } }
    const int xa = ((lane & 15) >> 1) & 3, xb = ((lane & 7) >> 1) & 3;
    unsigned aaddr[2], baddr[2];
    #pragma unroll
    for (int q = 0; q < 2; q++) {
        aaddr[q] = sbase + (wm * 64 + (lane & 15)) * 64 + (((2 * q + (lane >> 4)) ^ xa) << 4);
        baddr[q] = sbase + ST * AS + (wn * 64 + (lane >> 4) * 8 + (lane & 7)) * 64 + (((2 * q + ((lane >> 3) & 1)) ^ xb) << 4);
    }
    unsigned fa[2][MI][4], fb[2][NI][2];
    #define TN_FRAGS(buf, stage, q) do { \
        _Pragma("unroll") \
        for (int mi = 0; mi < MI; mi++) \
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" \
                : "=r"(fa[buf][mi][0]), "=r"(fa[buf][mi][1]), "=r"(fa[buf][mi][2]), "=r"(fa[buf][mi][3]) : "r"(aaddr[q] + (stage) * AS + mi * 16 * 64)); \
        _Pragma("unroll") \
        for (int ni = 0; ni < NI; ni += 2) \
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" \
                : "=r"(fb[buf][ni][0]), "=r"(fb[buf][ni][1]), "=r"(fb[buf][ni + 1][0]), "=r"(fb[buf][ni + 1][1]) : "r"(baddr[q] + (stage) * BS + ni * 8 * 64)); \
    } while (0)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(ST - 2));
    __syncthreads();
    TN_FRAGS(0, 0, 0);
    int cur = 0;
    #pragma unroll 2
    for (int kt = 0; kt < nk; ++kt) {
        #pragma unroll
        for (int q = 0; q < 2; q++) {
            if (q == 0) {
                int nx = kt + ST - 1;
                if (nx < nk) { TN_LOAD(cur == 0 ? ST - 1 : cur - 1, nx * BK); } else { asm volatile("cp.async.commit_group;\n" ::); }
                TN_FRAGS(1, cur, 1);
            } else if (kt + 1 < nk) {
                asm volatile("cp.async.wait_group %0;\n" :: "n"(ST - 2));
                __syncthreads();
                TN_FRAGS(0, cur + 1 == ST ? 0 : cur + 1, 0);
            }
            #pragma unroll
            for (int mi = 0; mi < MI; mi++)
                #pragma unroll
                for (int ni = 0; ni < NI; ni++) {
                    if (H) {
                        asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                            : "+r"(hac[mi][ni][0]), "+r"(hac[mi][ni][1])
                            : "r"(fa[q][mi][0]), "r"(fa[q][mi][1]), "r"(fa[q][mi][2]), "r"(fa[q][mi][3]), "r"(fb[q][ni][0]), "r"(fb[q][ni][1]));
                    } else {
                        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                            : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]), "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                            : "r"(fa[q][mi][0]), "r"(fa[q][mi][1]), "r"(fa[q][mi][2]), "r"(fa[q][mi][3]), "r"(fb[q][ni][0]), "r"(fb[q][ni][1]));
                    }
                }
        }
        cur = cur + 1 == ST ? 0 : cur + 1;
#if defined(OJAS_TN_MATMUL) || defined(OJAS_TN_BLOCKS)
        if (H && (kt & 3) == 3) {
            #pragma unroll
            for (int mi = 0; mi < MI; mi++)
                #pragma unroll
                for (int ni = 0; ni < NI; ni++)
                    #pragma unroll
                    for (int hh = 0; hh < 2; hh++) {
                        asm("add.rn.f16x2 %0, %1, %2;" : "=r"(big[mi][ni][hh]) : "r"(big[mi][ni][hh]), "r"(hac[mi][ni][hh]));
                        hac[mi][ni][hh] = 0u;
                    }
        }
#endif
    }
    #undef TN_LOAD
    #undef TN_FRAGS
    // Epilogue: the sums go to shared memory (the stages are free once every copy has landed and every
    // warp has read its fragments), then rows leave 16 bytes to a thread, coalesced, the bias and the
    // activation applied by a loop of one short body (inlined in each of the 64 fragment pairs the
    // activation made this kernel 86000 instructions, more than the instruction cache holds).
    // The arithmetic and its rounding are cnn_igemm_body's, per element.
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
#if defined(OJAS_TN_MATMUL)
    if (!H) {
        // f32 sums and an f32 result: straight from the accumulators, so a sum beyond f16's range stays
        // (the staged tile below is f16). A quad of lanes writes 32 contiguous bytes of a row: whole sectors.
        const int R = lane >> 2, Q = lane & 3;
        #pragma unroll
        for (int mi = 0; mi < MI; mi++)
            #pragma unroll
            for (int hh = 0; hh < 2; hh++) {
                const int m = m0 + wm * 64 + mi * 16 + hh * 8 + R;
                if (m >= M) continue;
                #pragma unroll
                for (int ni = 0; ni < NI; ni++) {
                    const int n = n0 + wn * 64 + ni * 8 + 2 * Q;
                    if (n >= N) continue;  // N is a multiple of 4: both of a pair or neither
                    float2 b = has_bias ? *(const float2*)((const float*)bias + n) : make_float2(0.f, 0.f);
#ifdef OJAS_TN_OUT16
                    // the activation of the f32 sum, rounded to f16 once (the staged tile below would round the sum first)
                    float v0 = acc[mi][ni][hh * 2] + b.x, v1 = acc[mi][ni][hh * 2 + 1] + b.y;
                    if (act != 0) { v0 = cnn_act_slow(v0, act); v1 = cnn_act_slow(v1, act); }
                    *(__half2*)((__half*)y + (long long)m * N + n) = __floats2half2_rn(v0, v1);
#else
                    *(float2*)((float*)y + (long long)m * N + n) = make_float2(acc[mi][ni][hh * 2] + b.x, acc[mi][ni][hh * 2 + 1] + b.y);
#endif
                }
            }
        return;
    }
#endif
    constexpr int EP = BN + 8;  // halves to a row of the staged tile: the 4-byte writes below do not collide
    __half* et = (__half*)smem_t;
    const int R = lane >> 2, Q = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < MI; mi++)
        #pragma unroll
        for (int hh = 0; hh < 2; hh++)
            #pragma unroll
            for (int ni = 0; ni < NI; ni++) {
                unsigned u;
                if (H) {
#if defined(OJAS_TN_MATMUL) || defined(OJAS_TN_BLOCKS)
                    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(u) : "r"(big[mi][ni][hh]), "r"(hac[mi][ni][hh]));
#else
                    u = hac[mi][ni][hh];
#endif
                } else {
                    __half2 p = __halves2half2(__float2half(acc[mi][ni][hh * 2]), __float2half(acc[mi][ni][hh * 2 + 1]));
                    u = *reinterpret_cast<unsigned*>(&p);
                }
                *(unsigned*)(et + (wm * 64 + mi * 16 + hh * 8 + R) * EP + wn * 64 + ni * 8 + 2 * Q) = u;
            }
    __syncthreads();
    const bool dense_out = oimg == opix * N;  // contiguous output rows
    const int ec = tid & 15, nc = n0 + ec * 8;  // this thread's 8 channels
    float eb[8], ef[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) {
#ifdef OJAS_TN_MATMUL
        eb[j] = has_bias && nc + j < N ? ((const float*)bias)[nc + j] : 0.f;  // a matrix's bias is f32
#else
        eb[j] = has_bias && nc + j < N ? __half2float(bias[nc + j]) : 0.f;
#endif
        ef[j] = act == CNN_ACT_FLOOR && nc + j < N ? __half2float(bias[N + nc + j]) : 0.f;
    }
    #pragma nounroll
    for (int it = 0; it < BM / 16; it++) {
        int r = (tid >> 4) + it * 16, m = m0 + r;
        if (m >= M || nc >= N) continue;
        long long yo = (dense_out ? (long long)m * N : (long long)(m / opix) * oimg + yoff[m % opix]) + nc;
        union { uint4 u; __half h[8]; } in, out;
        in.u = *(const uint4*)(et + r * EP + ec * 8);
#if defined(OJAS_TN_MATMUL) && defined(OJAS_TN_OUT16)
        // a matrix multiply for a matrix that follows: f16, its bias added and its activation applied
        // to the f32 sum here (N is a multiple of 8)
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            float v = __half2float(in.h[j]) + eb[j];
            if (act != 0) v = cnn_act_slow(v, act);
            out.h[j] = __float2half(v);
        }
        if (nc + 8 <= N) *(uint4*)(y + yo) = out.u;
        continue;
#elif defined(OJAS_TN_MATMUL)
        // a matrix multiply writes f32, its bias added here
        float* to = (float*)y + yo;
        #pragma unroll
        for (int j = 0; j < 8; j += 4)
            if (nc + j + 4 <= N)  // N and the row's start are multiples of 4 for every matrix here
                *(float4*)(to + j) = make_float4(__half2float(in.h[j]) + eb[j], __half2float(in.h[j + 1]) + eb[j + 1],
                    __half2float(in.h[j + 2]) + eb[j + 2], __half2float(in.h[j + 3]) + eb[j + 3]);
        continue;
#endif
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            float v = __half2float(in.h[j]);
            if (has_bias) v = __half2float(__float2half(v + eb[j]));
            if (act == CNN_ACT_FLOOR) v = fmaxf(v, ef[j]);
            else if (H && act == 1) v = __fdividef(v, 1.f + __expf(-v));   // SiLU, sigmoid: the hardware's exp2 and
            else if (H && act == 2) v = __fdividef(1.f, 1.f + __expf(-v));  // reciprocal, not libm's (sums are in f16 here anyway)
            else if (act != 0) v = cnn_act_slow(v, act);
            out.h[j] = __float2half(v);
        }
        if (nc + 8 <= N && ((yo | (long long)(size_t)y) & 7) == 0 && (((size_t)y + yo * 2) & 15) == 0) {
            *(uint4*)(y + yo) = out.u;
        } else {
            #pragma unroll
            for (int j = 0; j < 8; j++) if (nc + j < N) y[yo + j] = out.h[j];
        }
    }
}
template <bool H>
__device__ __forceinline__ void cnn_igemm_tn_body(const __half* x, const __half* w,
    __half* y, const int* xoff, const int* yoff, const int* toff, const __half* bias, int M, int N,
    int K, int kpad, int opix, int iimg, int oimg, int cin, int ntaps, int act, int has_bias) {
    // one tap or several, decided once: each instance has only its own loader (both in one made 188 registers)
    if (ntaps == 1) cnn_igemm_tn_impl<H, false>(x, w, y, xoff, yoff, toff, bias, M, N, K, kpad, opix, iimg, oimg, cin, ntaps, act, has_bias);
    else cnn_igemm_tn_impl<H, true>(x, w, y, xoff, yoff, toff, bias, M, N, K, kpad, opix, iimg, oimg, cin, ntaps, act, has_bias);
}
// entries: N tile 128 / 64 / 32 on 128 rows, and N tile 64 / 32 on 64 or 32 rows (a block
// of two warps per 32 rows) for layers with too few pixels to fill the card with 128;
// 2 stages here: more cost resident blocks, which pays only on some layers
extern "C" __global__ void __launch_bounds__(256, 1) cnn_igemm128x2_f16(const __half* x, const __half* w, __half* y,
    const int* xoff, const int* yoff, const int* toff, const __half* bias, int M, int N, int K, int kpad,
    int opix, int iimg, int oimg, int cin, int ntaps, int act, int has_bias) {
    cnn_igemm_body<128, 128, 2>(x, w, y, xoff, yoff, toff, bias, M, N, K, kpad, opix, iimg, oimg, cin, ntaps, act, has_bias);
}
extern "C" __global__ void __launch_bounds__(256, 1) cnn_igemm64x2_f16(const __half* x, const __half* w, __half* y,
    const int* xoff, const int* yoff, const int* toff, const __half* bias, int M, int N, int K, int kpad,
    int opix, int iimg, int oimg, int cin, int ntaps, int act, int has_bias) {
    cnn_igemm_body<128, 64, 2>(x, w, y, xoff, yoff, toff, bias, M, N, K, kpad, opix, iimg, oimg, cin, ntaps, act, has_bias);
}
extern "C" __global__ void __launch_bounds__(256, 1) cnn_igemm32x2_f16(const __half* x, const __half* w, __half* y,
    const int* xoff, const int* yoff, const int* toff, const __half* bias, int M, int N, int K, int kpad,
    int opix, int iimg, int oimg, int cin, int ntaps, int act, int has_bias) {
    cnn_igemm_body<128, 32, 2>(x, w, y, xoff, yoff, toff, bias, M, N, K, kpad, opix, iimg, oimg, cin, ntaps, act, has_bias);
}
extern "C" __global__ void __launch_bounds__(128, 1) cnn_igemm64m64x2_f16(const __half* x, const __half* w, __half* y,
    const int* xoff, const int* yoff, const int* toff, const __half* bias, int M, int N, int K, int kpad,
    int opix, int iimg, int oimg, int cin, int ntaps, int act, int has_bias) {
    cnn_igemm_body<64, 64, 2>(x, w, y, xoff, yoff, toff, bias, M, N, K, kpad, opix, iimg, oimg, cin, ntaps, act, has_bias);
}
extern "C" __global__ void __launch_bounds__(128, 1) cnn_igemm64m32x2_f16(const __half* x, const __half* w, __half* y,
    const int* xoff, const int* yoff, const int* toff, const __half* bias, int M, int N, int K, int kpad,
    int opix, int iimg, int oimg, int cin, int ntaps, int act, int has_bias) {
    cnn_igemm_body<64, 32, 2>(x, w, y, xoff, yoff, toff, bias, M, N, K, kpad, opix, iimg, oimg, cin, ntaps, act, has_bias);
}
extern "C" __global__ void __launch_bounds__(64, 1) cnn_igemm32m64x2_f16(const __half* x, const __half* w, __half* y,
    const int* xoff, const int* yoff, const int* toff, const __half* bias, int M, int N, int K, int kpad,
    int opix, int iimg, int oimg, int cin, int ntaps, int act, int has_bias) {
    cnn_igemm_body<32, 64, 2>(x, w, y, xoff, yoff, toff, bias, M, N, K, kpad, opix, iimg, oimg, cin, ntaps, act, has_bias);
}
extern "C" __global__ void __launch_bounds__(64, 1) cnn_igemm32m32x2_f16(const __half* x, const __half* w, __half* y,
    const int* xoff, const int* yoff, const int* toff, const __half* bias, int M, int N, int K, int kpad,
    int opix, int iimg, int oimg, int cin, int ntaps, int act, int has_bias) {
    cnn_igemm_body<32, 32, 2>(x, w, y, xoff, yoff, toff, bias, M, N, K, kpad, opix, iimg, oimg, cin, ntaps, act, has_bias);
}
// 32 x 32 and 16 x 32 with 16 rows per warp (`ConvVariant::Narrow`)
extern "C" __global__ void __launch_bounds__(128, 1) cnn_igemm32m32k32s2w16_f16(const __half* x, const __half* w, __half* y,
    const int* xoff, const int* yoff, const int* toff, const __half* bias, int M, int N, int K, int kpad,
    int opix, int iimg, int oimg, int cin, int ntaps, int act, int has_bias) {
    cnn_igemm_body<32, 32, 2, 32, 1>(x, w, y, xoff, yoff, toff, bias, M, N, K, kpad, opix, iimg, oimg, cin, ntaps, act, has_bias);
}
extern "C" __global__ void __launch_bounds__(128, 1) cnn_igemm32m32k32s3w16_f16(const __half* x, const __half* w, __half* y,
    const int* xoff, const int* yoff, const int* toff, const __half* bias, int M, int N, int K, int kpad,
    int opix, int iimg, int oimg, int cin, int ntaps, int act, int has_bias) {
    cnn_igemm_body<32, 32, 3, 32, 1>(x, w, y, xoff, yoff, toff, bias, M, N, K, kpad, opix, iimg, oimg, cin, ntaps, act, has_bias);
}
extern "C" __global__ void __launch_bounds__(128, 1) cnn_igemm32m32k64s2w16_f16(const __half* x, const __half* w, __half* y,
    const int* xoff, const int* yoff, const int* toff, const __half* bias, int M, int N, int K, int kpad,
    int opix, int iimg, int oimg, int cin, int ntaps, int act, int has_bias) {
    cnn_igemm_body<32, 32, 2, 64, 1>(x, w, y, xoff, yoff, toff, bias, M, N, K, kpad, opix, iimg, oimg, cin, ntaps, act, has_bias);
}
extern "C" __global__ void __launch_bounds__(64, 1) cnn_igemm16m32k32s2w16_f16(const __half* x, const __half* w, __half* y,
    const int* xoff, const int* yoff, const int* toff, const __half* bias, int M, int N, int K, int kpad,
    int opix, int iimg, int oimg, int cin, int ntaps, int act, int has_bias) {
    cnn_igemm_body<16, 32, 2, 32, 1>(x, w, y, xoff, yoff, toff, bias, M, N, K, kpad, opix, iimg, oimg, cin, ntaps, act, has_bias);
}
extern "C" __global__ void __launch_bounds__(64, 1) cnn_igemm16m32k32s3w16_f16(const __half* x, const __half* w, __half* y,
    const int* xoff, const int* yoff, const int* toff, const __half* bias, int M, int N, int K, int kpad,
    int opix, int iimg, int oimg, int cin, int ntaps, int act, int has_bias) {
    cnn_igemm_body<16, 32, 3, 32, 1>(x, w, y, xoff, yoff, toff, bias, M, N, K, kpad, opix, iimg, oimg, cin, ntaps, act, has_bias);
}
extern "C" __global__ void __launch_bounds__(64, 1) cnn_igemm16m32k64s2w16_f16(const __half* x, const __half* w, __half* y,
    const int* xoff, const int* yoff, const int* toff, const __half* bias, int M, int N, int K, int kpad,
    int opix, int iimg, int oimg, int cin, int ntaps, int act, int has_bias) {
    cnn_igemm_body<16, 32, 2, 64, 1>(x, w, y, xoff, yoff, toff, bias, M, N, K, kpad, opix, iimg, oimg, cin, ntaps, act, has_bias);
}
// 32 channels wide with deeper loading or a 64-wide K step (`ConvVariant::Deep`)
extern "C" __global__ void __launch_bounds__(256, 1) cnn_igemm128m32k32s3_f16(const __half* x, const __half* w, __half* y,
    const int* xoff, const int* yoff, const int* toff, const __half* bias, int M, int N, int K, int kpad,
    int opix, int iimg, int oimg, int cin, int ntaps, int act, int has_bias) {
    cnn_igemm_body<128, 32, 3>(x, w, y, xoff, yoff, toff, bias, M, N, K, kpad, opix, iimg, oimg, cin, ntaps, act, has_bias);
}
extern "C" __global__ void __launch_bounds__(256, 1) cnn_igemm128m32k64s2_f16(const __half* x, const __half* w, __half* y,
    const int* xoff, const int* yoff, const int* toff, const __half* bias, int M, int N, int K, int kpad,
    int opix, int iimg, int oimg, int cin, int ntaps, int act, int has_bias) {
    cnn_igemm_body<128, 32, 2, 64>(x, w, y, xoff, yoff, toff, bias, M, N, K, kpad, opix, iimg, oimg, cin, ntaps, act, has_bias);
}
extern "C" __global__ void __launch_bounds__(256, 1) cnn_igemm128m32k64s4_f16(const __half* x, const __half* w, __half* y,
    const int* xoff, const int* yoff, const int* toff, const __half* bias, int M, int N, int K, int kpad,
    int opix, int iimg, int oimg, int cin, int ntaps, int act, int has_bias) {
    cnn_igemm_body<128, 32, 4, 64>(x, w, y, xoff, yoff, toff, bias, M, N, K, kpad, opix, iimg, oimg, cin, ntaps, act, has_bias);
}
extern "C" __global__ void __launch_bounds__(128, 1) cnn_igemm64m32k32s3_f16(const __half* x, const __half* w, __half* y,
    const int* xoff, const int* yoff, const int* toff, const __half* bias, int M, int N, int K, int kpad,
    int opix, int iimg, int oimg, int cin, int ntaps, int act, int has_bias) {
    cnn_igemm_body<64, 32, 3>(x, w, y, xoff, yoff, toff, bias, M, N, K, kpad, opix, iimg, oimg, cin, ntaps, act, has_bias);
}
extern "C" __global__ void __launch_bounds__(128, 1) cnn_igemm64m32k64s2_f16(const __half* x, const __half* w, __half* y,
    const int* xoff, const int* yoff, const int* toff, const __half* bias, int M, int N, int K, int kpad,
    int opix, int iimg, int oimg, int cin, int ntaps, int act, int has_bias) {
    cnn_igemm_body<64, 32, 2, 64>(x, w, y, xoff, yoff, toff, bias, M, N, K, kpad, opix, iimg, oimg, cin, ntaps, act, has_bias);
}
extern "C" __global__ void __launch_bounds__(128, 1) cnn_igemm64m32k64s5_f16(const __half* x, const __half* w, __half* y,
    const int* xoff, const int* yoff, const int* toff, const __half* bias, int M, int N, int K, int kpad,
    int opix, int iimg, int oimg, int cin, int ntaps, int act, int has_bias) {
    cnn_igemm_body<64, 32, 5, 64>(x, w, y, xoff, yoff, toff, bias, M, N, K, kpad, opix, iimg, oimg, cin, ntaps, act, has_bias);
}
extern "C" __global__ void __launch_bounds__(64, 1) cnn_igemm32m32k32s3_f16(const __half* x, const __half* w, __half* y,
    const int* xoff, const int* yoff, const int* toff, const __half* bias, int M, int N, int K, int kpad,
    int opix, int iimg, int oimg, int cin, int ntaps, int act, int has_bias) {
    cnn_igemm_body<32, 32, 3>(x, w, y, xoff, yoff, toff, bias, M, N, K, kpad, opix, iimg, oimg, cin, ntaps, act, has_bias);
}
extern "C" __global__ void __launch_bounds__(64, 1) cnn_igemm32m32k64s2_f16(const __half* x, const __half* w, __half* y,
    const int* xoff, const int* yoff, const int* toff, const __half* bias, int M, int N, int K, int kpad,
    int opix, int iimg, int oimg, int cin, int ntaps, int act, int has_bias) {
    cnn_igemm_body<32, 32, 2, 64>(x, w, y, xoff, yoff, toff, bias, M, N, K, kpad, opix, iimg, oimg, cin, ntaps, act, has_bias);
}
extern "C" __global__ void __launch_bounds__(64, 1) cnn_igemm32m32k64s5_f16(const __half* x, const __half* w, __half* y,
    const int* xoff, const int* yoff, const int* toff, const __half* bias, int M, int N, int K, int kpad,
    int opix, int iimg, int oimg, int cin, int ntaps, int act, int has_bias) {
    cnn_igemm_body<32, 32, 5, 64>(x, w, y, xoff, yoff, toff, bias, M, N, K, kpad, opix, iimg, oimg, cin, ntaps, act, has_bias);
}

// The conv tiles of 32 x 64 per warp (cnn_cv): the structure of cnn_igemm_tn_impl (3 or 4 stages of
// cp.async, rows of 64 bytes swizzled by chunk ^ ((row >> 1) & 3), ldmatrix, the next k16 step's
// fragments loaded before this one's mmas) with the block shape a parameter: BM x BN over WM x WN warps,
// a K range of its own (split-K: the sums of the parts are added in f32 by cnn_cv_fin_f16), and the
// sums of every 128 inputs in f16 (H) added into f32 registers, which is rounder than the 256 x 128 tile's
// f16 adds. SPLIT writes the f32 sums of this block's K range to part[z][M][N] and no more.
// Grid: the tile columns and rows by `igemm_grid`'s rule, z = the part of K.
template <int BM, int BN, int ST, bool H, bool SPLIT, bool MT>
__device__ __forceinline__ void cnn_cv_impl(const __half* x, const __half* w,
    __half* y, const int* xoff, const int* yoff, const int* toff, const __half* bias, int M, int N,
    int K, int kpad, int opix, int iimg, int oimg, int cin, int ntaps, int act, int has_bias, int splits) {
    constexpr int WM = BM / 32, WN = BN / 64, TH = 32 * WM * WN, MI = 2, NI = 8, BK = 32;
    constexpr int AS = BM * 64, BS = BN * 64, IA = BM * 4 / TH, IB = BN * 4 / TH, RS = TH / 4;
    static_assert(IA >= 1 && IB >= 1, "copies per thread");
    extern __shared__ __align__(128) unsigned char smem_t[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(smem_t);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wm = warp % WM, wn = warp / WM;
    const bool nfirst = M > N && (M + BM - 1) / BM <= 65535;
    const int m0 = (nfirst ? blockIdx.y : blockIdx.x) * BM, n0 = (nfirst ? blockIdx.x : blockIdx.y) * BN;
    const int ch = tid & 3, rr = tid >> 2;
    const int nkall = (K + BK - 1) / BK;
    const int kb = SPLIT ? (int)(((long long)blockIdx.z * nkall) / splits) : 0;
    const int nk = SPLIT ? (int)(((long long)(blockIdx.z + 1) * nkall) / splits) - kb : nkall;
    const bool dense = !MT && iimg == opix * cin;
    const __half* asrc[IA]; bool aval[IA]; unsigned adst[IA];
    #pragma unroll
    for (int it = 0; it < IA; it++) {
        int r = rr + it * RS, m = m0 + r;
        aval[it] = m < M;
        long long ro = !aval[it] ? 0 : dense ? (long long)m * cin : (long long)(m / opix) * iimg + xoff[m % opix];
        asrc[it] = x + ro + ch * 8;
        adst[it] = sbase + r * 64 + ((ch ^ ((r >> 1) & 3)) << 4);
    }
    const __half* bsrc[IB]; int bbytes[IB]; unsigned bdst[IB];
    #pragma unroll
    for (int it = 0; it < IB; it++) {
        int r = rr + it * RS, n = n0 + r;
        bbytes[it] = n < N ? 16 : 0;
        bsrc[it] = w + (long long)(n < N ? n : 0) * kpad + ch * 8;
        bdst[it] = sbase + ST * AS + r * 64 + ((ch ^ ((r >> 1) & 3)) << 4);
    }
    #define CV_LOAD(stage, k0) do { \
        int kk = (k0) + ch * 8, koff = (k0), abytes = kk < K ? 16 : 0; \
        if (MT) { int tap = kk / cin; koff = toff[tap] + (k0) - tap * cin; } \
        _Pragma("unroll") \
        for (int it = 0; it < IA; it++) \
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(adst[it] + (stage) * AS), "l"(asrc[it] + koff), "r"(aval[it] ? abytes : 0)); \
        _Pragma("unroll") \
        for (int it = 0; it < IB; it++) \
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(bdst[it] + (stage) * BS), "l"(bsrc[it] + (k0)), "r"(bbytes[it])); \
        asm volatile("cp.async.commit_group;\n" ::); \
    } while (0)
    float acc[MI][NI][4];
    unsigned hac[MI][NI][2];
    #pragma unroll
    for (int a = 0; a < MI; a++)
        #pragma unroll
        for (int b = 0; b < NI; b++) {
            #pragma unroll
            for (int c = 0; c < 4; c++) acc[a][b][c] = 0.f;
            hac[a][b][0] = 0u; hac[a][b][1] = 0u;
        }
    #pragma unroll
    for (int s = 0; s < ST - 1; s++) { if (s < nk) { CV_LOAD(s, (kb + s) * BK); } else { asm volatile("cp.async.commit_group;\n" ::); } }
    const int xa = ((lane & 15) >> 1) & 3, xb = ((lane & 7) >> 1) & 3;
    unsigned aaddr[2], baddr[2];
    #pragma unroll
    for (int q = 0; q < 2; q++) {
        aaddr[q] = sbase + (wm * 32 + (lane & 15)) * 64 + (((2 * q + (lane >> 4)) ^ xa) << 4);
        baddr[q] = sbase + ST * AS + (wn * 64 + (lane >> 4) * 8 + (lane & 7)) * 64 + (((2 * q + ((lane >> 3) & 1)) ^ xb) << 4);
    }
    unsigned fa[2][MI][4], fb[2][NI][2];
    #define CV_FRAGS(buf, stage, q) do { \
        _Pragma("unroll") \
        for (int mi = 0; mi < MI; mi++) \
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" \
                : "=r"(fa[buf][mi][0]), "=r"(fa[buf][mi][1]), "=r"(fa[buf][mi][2]), "=r"(fa[buf][mi][3]) : "r"(aaddr[q] + (stage) * AS + mi * 16 * 64)); \
        _Pragma("unroll") \
        for (int ni = 0; ni < NI; ni += 2) \
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" \
                : "=r"(fb[buf][ni][0]), "=r"(fb[buf][ni][1]), "=r"(fb[buf][ni + 1][0]), "=r"(fb[buf][ni + 1][1]) : "r"(baddr[q] + (stage) * BS + ni * 8 * 64)); \
    } while (0)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(ST - 2));
    __syncthreads();
    CV_FRAGS(0, 0, 0);
    int cur = 0;
    #pragma unroll 2
    for (int kt = 0; kt < nk; ++kt) {
        #pragma unroll
        for (int q = 0; q < 2; q++) {
            if (q == 0) {
                int nx = kt + ST - 1;
                if (nx < nk) { CV_LOAD(cur == 0 ? ST - 1 : cur - 1, (kb + nx) * BK); } else { asm volatile("cp.async.commit_group;\n" ::); }
                CV_FRAGS(1, cur, 1);
            } else if (kt + 1 < nk) {
                asm volatile("cp.async.wait_group %0;\n" :: "n"(ST - 2));
                __syncthreads();
                CV_FRAGS(0, cur + 1 == ST ? 0 : cur + 1, 0);
            }
            #pragma unroll
            for (int mi = 0; mi < MI; mi++)
                #pragma unroll
                for (int ni = 0; ni < NI; ni++) {
                    if (H) {
                        asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                            : "+r"(hac[mi][ni][0]), "+r"(hac[mi][ni][1])
                            : "r"(fa[q][mi][0]), "r"(fa[q][mi][1]), "r"(fa[q][mi][2]), "r"(fa[q][mi][3]), "r"(fb[q][ni][0]), "r"(fb[q][ni][1]));
                    } else {
                        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                            : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]), "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                            : "r"(fa[q][mi][0]), "r"(fa[q][mi][1]), "r"(fa[q][mi][2]), "r"(fa[q][mi][3]), "r"(fb[q][ni][0]), "r"(fb[q][ni][1]));
                    }
                }
        }
        cur = cur + 1 == ST ? 0 : cur + 1;
        if (H && ((kt & 3) == 3 || kt + 1 == nk)) {
            // the sums of up to 128 inputs, in f16, join the f32 sums
            #pragma unroll
            for (int mi = 0; mi < MI; mi++)
                #pragma unroll
                for (int ni = 0; ni < NI; ni++)
                    #pragma unroll
                    for (int hh = 0; hh < 2; hh++) {
                        __half2 p = *reinterpret_cast<__half2*>(&hac[mi][ni][hh]);
                        acc[mi][ni][hh * 2] += __low2float(p);
                        acc[mi][ni][hh * 2 + 1] += __high2float(p);
                        hac[mi][ni][hh] = 0u;
                    }
        }
    }
    #undef CV_LOAD
    #undef CV_FRAGS
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
    const int R = lane >> 2, Q = lane & 3;
    if (SPLIT) {
        float* part = (float*)y + (long long)blockIdx.z * M * N;
        #pragma unroll
        for (int mi = 0; mi < MI; mi++)
            #pragma unroll
            for (int hh = 0; hh < 2; hh++) {
                const int m = m0 + wm * 32 + mi * 16 + hh * 8 + R;
                if (m >= M) continue;
                #pragma unroll
                for (int ni = 0; ni < NI; ni++) {
                    const int n = n0 + wn * 64 + ni * 8 + 2 * Q;
                    if (n >= N) continue;
                    *(float2*)(part + (long long)m * N + n) = make_float2(acc[mi][ni][hh * 2], acc[mi][ni][hh * 2 + 1]);
                }
            }
        return;
    }
    constexpr int EP = BN + 8;
    __half* et = (__half*)smem_t;
    #pragma unroll
    for (int mi = 0; mi < MI; mi++)
        #pragma unroll
        for (int hh = 0; hh < 2; hh++)
            #pragma unroll
            for (int ni = 0; ni < NI; ni++) {
                __half2 p = __halves2half2(__float2half(acc[mi][ni][hh * 2]), __float2half(acc[mi][ni][hh * 2 + 1]));
                *(unsigned*)(et + (wm * 32 + mi * 16 + hh * 8 + R) * EP + wn * 64 + ni * 8 + 2 * Q) = *reinterpret_cast<unsigned*>(&p);
            }
    __syncthreads();
    constexpr int CPR = BN / 8, RP = TH / CPR;
    const bool dense_out = oimg == opix * N;
    const int ec = tid % CPR, nc = n0 + ec * 8;
    float eb[8], ef[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        eb[j] = has_bias && nc + j < N ? __half2float(bias[nc + j]) : 0.f;
        ef[j] = act == CNN_ACT_FLOOR && nc + j < N ? __half2float(bias[N + nc + j]) : 0.f;
    }
    #pragma nounroll
    for (int r = tid / CPR; r < BM; r += RP) {
        int m = m0 + r;
        if (m >= M || nc >= N) continue;
        long long yo = (dense_out ? (long long)m * N : (long long)(m / opix) * oimg + yoff[m % opix]) + nc;
        union { uint4 u; __half h[8]; } in, out;
        in.u = *(const uint4*)(et + r * EP + ec * 8);
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            float v = __half2float(in.h[j]);
            if (has_bias) v = __half2float(__float2half(v + eb[j]));
            if (act == CNN_ACT_FLOOR) v = fmaxf(v, ef[j]);
            else if (act != 0) v = cnn_act_slow(v, act);
            out.h[j] = __float2half(v);
        }
        if (nc + 8 <= N && ((yo | (long long)(size_t)y) & 7) == 0 && (((size_t)y + yo * 2) & 15) == 0) {
            *(uint4*)(y + yo) = out.u;
        } else {
            #pragma unroll
            for (int j = 0; j < 8; j++) if (nc + j < N) y[yo + j] = out.h[j];
        }
    }
}
template <int BM, int BN, int ST, bool H, bool SPLIT>
__device__ __forceinline__ void cnn_cv_body(const __half* x, const __half* w,
    __half* y, const int* xoff, const int* yoff, const int* toff, const __half* bias, int M, int N,
    int K, int kpad, int opix, int iimg, int oimg, int cin, int ntaps, int act, int has_bias, int splits) {
    if (ntaps == 1) cnn_cv_impl<BM, BN, ST, H, SPLIT, false>(x, w, y, xoff, yoff, toff, bias, M, N, K, kpad, opix, iimg, oimg, cin, ntaps, act, has_bias, splits);
    else cnn_cv_impl<BM, BN, ST, H, SPLIT, true>(x, w, y, xoff, yoff, toff, bias, M, N, K, kpad, opix, iimg, oimg, cin, ntaps, act, has_bias, splits);
}
#define CNN_CV_ENTRY(BM, BN, ST, H, SPLIT, NAME) \
extern "C" __global__ void __launch_bounds__((BM / 32) * (BN / 64) * 32, 1) NAME(const __half* x, const __half* w, __half* y, \
    const int* xoff, const int* yoff, const int* toff, const __half* bias, int M, int N, int K, int kpad, \
    int opix, int iimg, int oimg, int cin, int ntaps, int act, int has_bias, int splits) { \
    cnn_cv_body<BM, BN, ST, H, SPLIT>(x, w, y, xoff, yoff, toff, bias, M, N, K, kpad, opix, iimg, oimg, cin, ntaps, act, has_bias, splits); \
}
CNN_CV_ENTRY(256, 64, 3, false, false, cnn_cv256x64s3f_f16)
CNN_CV_ENTRY(256, 64, 3, false, true, cnn_cv256x64s3fp_f16)
CNN_CV_ENTRY(256, 64, 3, true, false, cnn_cv256x64s3h_f16)
CNN_CV_ENTRY(256, 64, 3, true, true, cnn_cv256x64s3hp_f16)
CNN_CV_ENTRY(128, 128, 3, false, false, cnn_cv128x128s3f_f16)
CNN_CV_ENTRY(128, 128, 3, false, true, cnn_cv128x128s3fp_f16)
CNN_CV_ENTRY(128, 128, 3, true, false, cnn_cv128x128s3h_f16)
CNN_CV_ENTRY(128, 128, 3, true, true, cnn_cv128x128s3hp_f16)
CNN_CV_ENTRY(128, 128, 4, false, false, cnn_cv128x128s4f_f16)
CNN_CV_ENTRY(128, 128, 4, false, true, cnn_cv128x128s4fp_f16)
CNN_CV_ENTRY(128, 128, 4, true, false, cnn_cv128x128s4h_f16)
CNN_CV_ENTRY(128, 128, 4, true, true, cnn_cv128x128s4hp_f16)
CNN_CV_ENTRY(128, 64, 3, false, false, cnn_cv128x64s3f_f16)
CNN_CV_ENTRY(128, 64, 3, false, true, cnn_cv128x64s3fp_f16)
CNN_CV_ENTRY(128, 64, 3, true, false, cnn_cv128x64s3h_f16)
CNN_CV_ENTRY(128, 64, 3, true, true, cnn_cv128x64s3hp_f16)
CNN_CV_ENTRY(128, 64, 4, false, false, cnn_cv128x64s4f_f16)
CNN_CV_ENTRY(128, 64, 4, false, true, cnn_cv128x64s4fp_f16)
CNN_CV_ENTRY(128, 64, 4, true, false, cnn_cv128x64s4h_f16)
CNN_CV_ENTRY(128, 64, 4, true, true, cnn_cv128x64s4hp_f16)
CNN_CV_ENTRY(64, 128, 3, false, false, cnn_cv64x128s3f_f16)
CNN_CV_ENTRY(64, 128, 3, false, true, cnn_cv64x128s3fp_f16)
CNN_CV_ENTRY(64, 128, 3, true, false, cnn_cv64x128s3h_f16)
CNN_CV_ENTRY(64, 128, 3, true, true, cnn_cv64x128s3hp_f16)
CNN_CV_ENTRY(64, 128, 4, false, false, cnn_cv64x128s4f_f16)
CNN_CV_ENTRY(64, 128, 4, false, true, cnn_cv64x128s4fp_f16)
CNN_CV_ENTRY(64, 128, 4, true, false, cnn_cv64x128s4h_f16)
CNN_CV_ENTRY(64, 128, 4, true, true, cnn_cv64x128s4hp_f16)
CNN_CV_ENTRY(64, 64, 3, false, false, cnn_cv64x64s3f_f16)
CNN_CV_ENTRY(64, 64, 3, false, true, cnn_cv64x64s3fp_f16)
CNN_CV_ENTRY(64, 64, 3, true, false, cnn_cv64x64s3h_f16)
CNN_CV_ENTRY(64, 64, 3, true, true, cnn_cv64x64s3hp_f16)
CNN_CV_ENTRY(64, 64, 4, false, false, cnn_cv64x64s4f_f16)
CNN_CV_ENTRY(64, 64, 4, false, true, cnn_cv64x64s4fp_f16)
CNN_CV_ENTRY(64, 64, 4, true, false, cnn_cv64x64s4h_f16)
CNN_CV_ENTRY(64, 64, 4, true, true, cnn_cv64x64s4hp_f16)

// The parts of a split K added in f32 (in order), the conv output rounded to f16, then bias and
// activation as the tiles do it. A thread to 8 channels; N a multiple of 8.
extern "C" __global__ void cnn_cv_fin_f16(const float* part, const __half* bias, __half* y, const int* yoff,
    int M, int N, int splits, int opix, int oimg, int act, int has_bias) {
    const int cpr = N / 8;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)M * cpr) return;
    const int m = (int)(i / cpr), nc = (int)(i % cpr) * 8;
    float s[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) s[j] = 0.f;
    for (int z = 0; z < splits; z++) {
        const float4* p = (const float4*)(part + ((long long)z * M + m) * N + nc);
        float4 a = p[0], b = p[1];
        s[0] += a.x; s[1] += a.y; s[2] += a.z; s[3] += a.w; s[4] += b.x; s[5] += b.y; s[6] += b.z; s[7] += b.w;
    }
    long long yo = (long long)(m / opix) * oimg + yoff[m % opix] + nc;
    union { uint4 u; __half h[8]; } out;
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        float v = __half2float(__float2half(s[j]));
        if (has_bias) v = __half2float(__float2half(v + __half2float(bias[nc + j])));
        if (act == CNN_ACT_FLOOR) v = fmaxf(v, __half2float(bias[N + nc + j]));
        else if (act != 0) v = cnn_act_slow(v, act);
        out.h[j] = __float2half(v);
    }
    if (((yo | (long long)(size_t)y) & 7) == 0 && (((size_t)y + yo * 2) & 15) == 0) *(uint4*)(y + yo) = out.u;
    else {
        #pragma unroll
        for (int j = 0; j < 8; j++) y[yo + j] = out.h[j];
    }
}

// Zero the cells of padded NHWC buffers that no kernel writes, so memory another
// executor used can be reused: the pad border and spare columns (all cs channels),
// and channels [c, cs) of interior pixels. The border of one image is h + 1
// contiguous runs (top rows + first left pad; right pad + next left pad, h - 1
// times; last right pad + bottom rows); the slack is one run per interior pixel.
// A warp per run, 16-byte stores when aligned.
// One launch for many buffers: blockIdx.y = buffer, tab[9 * y ..] = (element
// offset from y (16-byte aligned), n, hp, wp, cs, pad, h, w, c).
// grid = (blocks, buffers), block = 256.
extern "C" __global__ void cnn_zero_pad_f16(__half* y, const int* tab) {
    const int* t = tab + 9 * blockIdx.y;
    int n = t[1], hp = t[2], wp = t[3], cs = t[4], pad = t[5], h = t[6], w = t[7], c = t[8];
    __half* base = y + (unsigned)t[0];
    long long isz = (long long)hp * wp * cs;
    long long nseg = h + 1, nsl = c < cs ? (long long)h * w : 0, per = nseg + nsl;
    int lane = threadIdx.x & 31;
    for (long long r = ((long long)blockIdx.x * 256 + threadIdx.x) >> 5; r < (long long)n * per; r += (long long)gridDim.x * 8) {
        long long img = r / per, k = r % per, start, len;
        if (k == 0) {
            start = 0; len = ((long long)pad * wp + pad) * cs;
        } else if (k < h) {
            start = ((long long)(pad + k - 1) * wp + pad + w) * cs; len = (long long)(wp - w) * cs;
        } else if (k == h) {
            start = ((long long)(pad + h - 1) * wp + pad + w) * cs; len = isz - start;
        } else {
            long long p = k - nseg;
            start = ((long long)(pad + p / w) * wp + pad + p % w) * cs + c; len = cs - c;
        }
        __half* s = base + img * isz + start;
        if (((start | len | isz) & 7) == 0) {
            for (long long j = lane; j < len / 8; j += 32) ((uint4*)s)[j] = make_uint4(0, 0, 0, 0);
        } else {
            for (long long j = lane; j < len; j += 32) s[j] = __float2half(0.f);
        }
    }
}

// Direct convolution on the tensor cores, NHWC, groups == 1. The two entries are
// generated from one template at the end of this source (see `conv_kernels`).
//
// Y = W · unfold(X) with patch order j = (ky*kwe + kx)*C + ic, so one patch row
// (kwe*C halves, a multiple of 16) is a contiguous run of the padded NHWC input and
// every B operand word is a direct 2-half read. A is the host-packed lane-register
// form of W (see conv::pack_weights). fp16 m16n8k16 `mma` layout, lane L = 4R + Q:
//   A words: rows {R, R+8} x cols {2Q,2Q+1 | 2Q+8,2Q+9}
//   B words: col R x rows {2Q,2Q+1 | 2Q+8,2Q+9}
//   C reg l: row (l/2)*8 + R, col 2Q + l%2
// A block holds ng = 2^lg 16-row output groups and 8/ng pixel tiles (npix raster
// pixels each); warp w computes group (w & (ng-1)) against tile (w >> lg), so narrow
// layers do not burn warps on zero rows.
// grid = (ceil(N*tpi / (8/ng)), ceil(ceil(out_c/16) / ng)), block = 256.
// `pstride` is the input's per-pixel channel stride (a view of a wider concat
// buffer); output strides are baked into tpy/oimg by the host. Per tile t, pixel i:
// tpo[t*64+i] = patch origin in the padded input image, tpy[t*64+i] = output offset.
// cnn_conv_f16 scatters the accumulators from registers and ignores bias/act (the
// executor then runs cnn_bias_act_nhwc); cnn_conv_fused_f16 applies them as
// y = act(f16(acc) + bias), parking its 16 x 64 tile in shared memory as f16 first
// (the rounding the vendor convolution library and the reference framework apply before the bias add) so lanes walk output
// channels with contiguous NHWC writes. Running the epilogue from the accumulator
// registers makes the compiler spill them: +35%, against ~5% via shared memory.

// Depthwise k x k (k in {3, 5}) on padded NHWC, two channels per thread
// (half2 loads: a warp reads 128 contiguous bytes), the pair's k*k weights in
// registers, float accumulation in kH-then-kW order, bias + activation fused
// (conv output rounded to f16 before the bias, as in the unfused path).
// Needs even ch / ics / ocs / channel offsets. Block = (image*out_h + oy,
// 64-channel chunk), 256 threads = 32 channel pairs x 8 pixel phases.
template <int K>
__device__ __forceinline__ void dw2_body(const __half* x, const __half* weight, __half* y,
        const __half* bias, int ch, int h, int w, int ipad, int wp, int img, int out_w,
        int sh, int sw, int pt, int pl, int opad, int owp, int oimg, int ics, int ocs,
        int act, int has_bias, int n, int oy, int c, int phase) {
    float2 wr[K * K];
    #pragma unroll
    for (int t = 0; t < K * K; t++)
        wr[t] = make_float2(__half2float(weight[c * K * K + t]), __half2float(weight[(c + 1) * K * K + t]));
    float b0 = 0.f, b1 = 0.f;
    if (has_bias) { b0 = __half2float(bias[c]); b1 = __half2float(bias[c + 1]); }
    const __half* xb = x + (long long)n * img + c;
    for (int ox = phase; ox < out_w; ox += 8) {
        float a0 = 0.f, a1 = 0.f;
        #pragma unroll
        for (int ky = 0; ky < K; ky++) {
            int iy = oy * sh - pt + ky;
            if (iy < 0 || iy >= h) continue;
            const __half* row = xb + (long long)(iy + ipad) * wp * ics;
            #pragma unroll
            for (int kx = 0; kx < K; kx++) {
                int ix = ox * sw - pl + kx;
                if (ix < 0 || ix >= w) continue;
                float2 f = __half22float2(*(const __half2*)(row + (long long)(ix + ipad) * ics));
                a0 += wr[ky * K + kx].x * f.x;
                a1 += wr[ky * K + kx].y * f.y;
            }
        }
        if (has_bias) {
            a0 = __half2float(__float2half(__half2float(__float2half(a0)) + b0));
            a1 = __half2float(__float2half(__half2float(__float2half(a1)) + b1));
        }
        *(__half2*)(y + (long long)n * oimg + ((long long)(oy + opad) * owp + ox + opad) * ocs + c) =
            __floats2half2_rn(cnn_act_f(a0, act), cnn_act_f(a1, act));
    }
}

// Sum or mean over long trailing rows (kinds 0 and 2 of cnn_reduce_last): one
// 256-thread block per row, the threads splitting its elements.
extern "C" __global__ void cnn_reduce_long_f16(const __half* x, __half* y, int len, int kind) {
    __shared__ float part[256];
    const __half* p = x + (long long)blockIdx.x * len;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < len; i += 256) acc += __half2float(p[i]);
    part[threadIdx.x] = acc;
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if (threadIdx.x < step) part[threadIdx.x] += part[threadIdx.x + step];
        __syncthreads();
    }
    if (threadIdx.x == 0) y[blockIdx.x] = __float2half(kind == 2 ? part[0] / len : part[0]);
}

// Convolution with a long patch and few output pixels (a pose or classifier head):
// one 256-thread block per (output pixel, 8 output channels), the threads splitting
// the kh*kw*cin terms of the patch. cnn_conv_f16 gives such a layer a handful of
// blocks and leaves the card idle. wt is [kh*kw*cin][cout] in (ky, kx, ic) order.
// The sum is rounded to storage before bias and activation, as cnn_bias_act rounds.
extern "C" __global__ void cnn_conv_deep_f16(const __half* x, const __half* wt, const __half* bias,
                                             __half* y, int cin, int h, int w, int ipad, int iwp,
                                             int iimg, int ics, int cout, int oh, int ow, int opad,
                                             int owp, int oimg, int ocs, int kh, int kw, int sh,
                                             int sw, int pt, int pl, int act, int has_bias) {
    __shared__ float part[256][8];
    int pixel = blockIdx.x, c0 = blockIdx.y * 8, tid = threadIdx.x;
    int ox = pixel % ow, t = pixel / ow, oy = t % oh, img = t / oh;
    int nc = cout - c0 < 8 ? cout - c0 : 8;
    int terms = kh * kw * cin;
    float acc[8];
    for (int c = 0; c < 8; c++) acc[c] = 0.0f;
    for (int j = tid; j < terms; j += 256) {
        int ic = j % cin, tap = j / cin, kx = tap % kw, ky = tap / kw;
        int iy = oy * sh - pt + ky, ix = ox * sw - pl + kx;
        if (iy < 0 || iy >= h || ix < 0 || ix >= w) continue;
        float v = __half2float(x[(long long)img * iimg + ((long long)(iy + ipad) * iwp + ix + ipad) * ics + ic]);
        const __half* wr = wt + (long long)j * cout + c0;
        for (int c = 0; c < nc; c++) acc[c] += v * __half2float(wr[c]);
    }
    for (int c = 0; c < 8; c++) part[tid][c] = acc[c];
    __syncthreads();
    if (tid >= nc) return;
    float sum = 0.0f;
    for (int i = 0; i < 256; i++) sum += part[i][tid];
    int c = c0 + tid;
    __half r = __float2half(sum);
    if (has_bias) r = __float2half(__half2float(r) + __half2float(bias[c]));
    if (act != 0) r = __float2half(cnn_act_f(__half2float(r), act));
    y[(long long)img * oimg + ((long long)(oy + opad) * owp + ox + opad) * ocs + c] = r;
}

// The same long-patch convolution on the tensor cores, split by tap: a warp takes one tap of the
// kh*kw and sixteen output pixels, runs the cin terms as m16n8k16 products (f32 sums) and writes the
// 32-wide partial rows part[tap][pixel]; cnn_conv_deepmma_fin_f16 adds the taps in order (so the bytes do
// not depend on scheduling), rounds to storage, adds the bias and applies the activation. cout <= 32,
// cin a multiple of 16, ics even. wt as for cnn_conv_deep_f16: [tap][cin][cout].
extern "C" __global__ void cnn_conv_deepmma_f16(const __half* x, const __half* wt, float* part,
                                                int cin, int h, int w, int ipad, int iwp, int iimg, int ics,
                                                int cout, int oh, int ow, int kh, int kw, int sh, int sw,
                                                int pt, int pl, int npix) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int tap = blockIdx.y * 8 + warp;
    if (tap >= kh * kw) return;
    int ky = tap / kw, kx = tap % kw, g = lane >> 2, t4 = lane & 3, m0 = blockIdx.x * 16;
    const __half* arow[2];
    bool aok[2];
    for (int r = 0; r < 2; r++) {
        int m = m0 + g + r * 8;
        int ox = m % ow, t = m / ow, oy = t % oh, img = t / oh;
        int iy = oy * sh - pt + ky, ix = ox * sw - pl + kx;
        aok[r] = m < npix && iy >= 0 && iy < h && ix >= 0 && ix < w;
        arow[r] = aok[r] ? x + (long long)img * iimg + ((long long)(iy + ipad) * iwp + ix + ipad) * ics : x;
    }
    float acc[4][4];
    for (int a = 0; a < 4; a++) for (int b = 0; b < 4; b++) acc[a][b] = 0.f;
    const __half* wtap = wt + (long long)tap * cin * cout;
    for (int k0 = 0; k0 < cin; k0 += 16) {
        unsigned a0 = aok[0] ? *(const unsigned*)(arow[0] + k0 + t4 * 2) : 0u;
        unsigned a1 = aok[1] ? *(const unsigned*)(arow[1] + k0 + t4 * 2) : 0u;
        unsigned a2 = aok[0] ? *(const unsigned*)(arow[0] + k0 + t4 * 2 + 8) : 0u;
        unsigned a3 = aok[1] ? *(const unsigned*)(arow[1] + k0 + t4 * 2 + 8) : 0u;
        #pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            if (nt * 8 >= cout) break;
            int n = nt * 8 + g;
            unsigned b0 = 0u, b1 = 0u;
            if (n < cout) {
                const __half* wp = wtap + (long long)(k0 + t4 * 2) * cout + n;
                __half2 p0 = __halves2half2(wp[0], wp[cout]);
                __half2 p1 = __halves2half2(wp[8 * cout], wp[9 * cout]);
                b0 = *reinterpret_cast<unsigned*>(&p0);
                b1 = *reinterpret_cast<unsigned*>(&p1);
            }
            asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    #pragma unroll
    for (int nt = 0; nt < 4; nt++) {
        int c = nt * 8 + t4 * 2;
        int m = m0 + g;
        if (m < npix) *(float2*)(part + ((long long)tap * npix + m) * 32 + c) = make_float2(acc[nt][0], acc[nt][1]);
        m += 8;
        if (m < npix) *(float2*)(part + ((long long)tap * npix + m) * 32 + c) = make_float2(acc[nt][2], acc[nt][3]);
    }
}

extern "C" __global__ void cnn_conv_deepmma_fin_f16(const float* part, const __half* bias, __half* y,
                                                    int total, int cout, int ntap, int npix, int oh, int ow,
                                                    int opad, int owp, int oimg, int ocs, int act, int has_bias) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int c = i % cout, m = i / cout;
    float sum = 0.0f;
    for (int tap = 0; tap < ntap; tap++) sum += part[((long long)tap * npix + m) * 32 + c];
    __half r = __float2half(sum);
    if (has_bias) r = __float2half(__half2float(r) + __half2float(bias[c]));
    if (act != 0) r = __float2half(cnn_act_f(__half2float(r), act));
    int ox = m % ow, t = m / ow, oy = t % oh, img = t / oh;
    y[(long long)img * oimg + ((long long)(oy + opad) * owp + ox + opad) * ocs + c] = r;
}

// cnn_conv_deep_f16 for eight neighbouring output pixels a block: the weights of a patch term are read
// once and used for all eight, where the block of one pixel read the whole slice of them again (1.4 GB
// through L2 on a pose head). Each pixel's sum is built exactly as there: the thread's terms in the
// same order, then the 256 partial sums added in order, so the bytes are the same. npix: output pixels.
extern "C" __global__ void cnn_conv_deep8_f16(const __half* x, const __half* wt, const __half* bias,
                                              __half* y, int cin, int h, int w, int ipad, int iwp,
                                              int iimg, int ics, int cout, int oh, int ow, int opad,
                                              int owp, int oimg, int ocs, int kh, int kw, int sh,
                                              int sw, int pt, int pl, int act, int has_bias, int npix) {
    __shared__ float part[256][33];  // 32 results of a round; 33 floats a row so the writes do not collide
    int pix0 = blockIdx.x * 8, c0 = blockIdx.y * 8, tid = threadIdx.x;
    int nc = cout - c0 < 8 ? cout - c0 : 8;
    int terms = kh * kw * cin;
    int oyp[8], oxp[8], imp[8];
    #pragma unroll
    for (int p = 0; p < 8; p++) {
        int pixel = pix0 + p < npix ? pix0 + p : npix - 1;  // a pixel past the end repeats the last: not stored
        oxp[p] = pixel % ow; int t = pixel / ow; oyp[p] = t % oh; imp[p] = t / oh;
    }
    float acc[8][8];
    #pragma unroll
    for (int p = 0; p < 8; p++)
        #pragma unroll
        for (int c = 0; c < 8; c++) acc[p][c] = 0.0f;
    for (int j = tid; j < terms; j += 256) {
        int ic = j % cin, tap = j / cin, kx = tap % kw, ky = tap / kw;
        float wv[8];
        const __half* wr = wt + (long long)j * cout + c0;
        #pragma unroll
        for (int c = 0; c < 8; c++) wv[c] = c < nc ? __half2float(wr[c]) : 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; p++) {
            int iy = oyp[p] * sh - pt + ky, ix = oxp[p] * sw - pl + kx;
            if (iy < 0 || iy >= h || ix < 0 || ix >= w) continue;
            float v = __half2float(x[(long long)imp[p] * iimg + ((long long)(iy + ipad) * iwp + ix + ipad) * ics + ic]);
            #pragma unroll
            for (int c = 0; c < 8; c++) acc[p][c] += v * wv[c];
        }
    }
    #pragma unroll
    for (int round = 0; round < 2; round++) {
        #pragma unroll
        for (int q = 0; q < 4; q++)
            #pragma unroll
            for (int c = 0; c < 8; c++) part[tid][q * 8 + c] = acc[round * 4 + q][c];
        __syncthreads();
        if (tid < 32) {
            int q = tid >> 3, c = tid & 7, p = round * 4 + q, pixel = pix0 + p;
            float sum = 0.0f;
            for (int i = 0; i < 256; i++) sum += part[i][tid];
            if (pixel < npix && c < nc) {
                int ox = pixel % ow, t = pixel / ow, oy = t % oh, img = t / oh, ch = c0 + c;
                __half r = __float2half(sum);
                if (has_bias) r = __float2half(__half2float(r) + __half2float(bias[ch]));
                if (act != 0) r = __float2half(cnn_act_f(__half2float(r), act));
                y[(long long)img * oimg + ((long long)(oy + opad) * owp + ox + opad) * ocs + ch] = r;
            }
        }
        __syncthreads();
    }
}

// cnn_topk_gather for f16 scores: the k-th largest is found on the 16-bit keys in four
// passes of a 16-bin count (the radix select above makes 32 passes over float keys), and
// rows of a multiple of 8 channels copy 16 bytes at a time. The same ranks and ties.
extern "C" __global__ void cnn_topk_gather16_f16(const __half* scores, const __half* data, __half* y,
                                                 int N, int C, int k) {
    __shared__ __half row[CNN_TOPK_SMEM];
    __shared__ int hist[16];
    __shared__ unsigned pick, need;
    int b = blockIdx.x;
    const __half* s = scores + (long long)b * N;
    bool staged = N <= CNN_TOPK_SMEM;
    if (staged) {
        for (int q = threadIdx.x; q < N; q += blockDim.x) row[q] = s[q];
        __syncthreads();
    }
    const __half* src = staged ? row : s;
    if (threadIdx.x == 0) { pick = 0; need = k; }
    for (int shift = 12; shift >= 0; shift -= 4) {
        if (threadIdx.x < 16) hist[threadIdx.x] = 0;
        __syncthreads();
        unsigned prefix = pick;
        int mine[16];
        for (int i = 0; i < 16; i++) mine[i] = 0;
        for (int q = threadIdx.x; q < N; q += blockDim.x) {
            unsigned h = __half_as_ushort(src[q]);
            unsigned key = (h & 0x8000u) ? (~h & 0xffffu) : (h | 0x8000u);
            if ((key >> (shift + 4)) == prefix) mine[(key >> shift) & 15]++;
        }
        for (int i = 0; i < 16; i++)
            if (mine[i]) atomicAdd(&hist[i], mine[i]);
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned left = need;
            int bin = 15;
            while (bin > 0 && (unsigned)hist[bin] < left) left -= hist[bin--];
            need = left;
            pick = (prefix << 4) | bin;
        }
        __syncthreads();
    }
    unsigned bits = (pick & 0x8000u) ? (pick & 0x7fffu) : (~pick & 0xffffu);
    unsigned kth = cnn_order_key(__half2float(__ushort_as_half((unsigned short)bits)));
#define CNN_TOPK_COPY_ROW                                                              \
    {                                                                                  \
        const __half* from = data + ((long long)b * N + j) * C;                        \
        __half* dst = y + ((long long)b * k + rank) * C;                               \
        if ((C & 7) == 0) {                                                            \
            for (int c = 0; c < C / 8; c++) ((uint4*)dst)[c] = ((const uint4*)from)[c]; \
        } else {                                                                       \
            for (int c = 0; c < C; c++) dst[c] = from[c];                              \
        }                                                                              \
    }
#pragma push_macro("LD")
#undef LD
#define LD(p, i) __half2float((p)[i])
    CNN_TOPK_EMIT(src, N, k, kth, CNN_TOPK_COPY_ROW);
#pragma pop_macro("LD")
}

// cnn_topk_gather16_f16 for two tensors that share the scores (DETR: the boxes and the
// features of the queries picked): the k-th largest is found once, and each selected row of
// both data (B,N,C) and data2 (B,N,C2) is copied. Same ranks and ties as two launches.
extern "C" __global__ void cnn_topk_gather2_f16(const __half* scores, const __half* data, __half* y,
                                                const __half* data2, __half* y2, int N, int C, int k, int C2) {
    __shared__ __half row[CNN_TOPK_SMEM];
    __shared__ int hist[16];
    __shared__ unsigned pick, need;
    int b = blockIdx.x;
    const __half* s = scores + (long long)b * N;
    bool staged = N <= CNN_TOPK_SMEM;
    if (staged) {
        for (int q = threadIdx.x; q < N; q += blockDim.x) row[q] = s[q];
        __syncthreads();
    }
    const __half* src = staged ? row : s;
    if (threadIdx.x == 0) { pick = 0; need = k; }
    for (int shift = 12; shift >= 0; shift -= 4) {
        if (threadIdx.x < 16) hist[threadIdx.x] = 0;
        __syncthreads();
        unsigned prefix = pick;
        int mine[16];
        for (int i = 0; i < 16; i++) mine[i] = 0;
        for (int q = threadIdx.x; q < N; q += blockDim.x) {
            unsigned h = __half_as_ushort(src[q]);
            unsigned key = (h & 0x8000u) ? (~h & 0xffffu) : (h | 0x8000u);
            if ((key >> (shift + 4)) == prefix) mine[(key >> shift) & 15]++;
        }
        for (int i = 0; i < 16; i++)
            if (mine[i]) atomicAdd(&hist[i], mine[i]);
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned left = need;
            int bin = 15;
            while (bin > 0 && (unsigned)hist[bin] < left) left -= hist[bin--];
            need = left;
            pick = (prefix << 4) | bin;
        }
        __syncthreads();
    }
    unsigned bits = (pick & 0x8000u) ? (pick & 0x7fffu) : (~pick & 0xffffu);
    unsigned kth = cnn_order_key(__half2float(__ushort_as_half((unsigned short)bits)));
#define CNN_TOPK_COPY_ROW                                                              \
    {                                                                                  \
        const __half* from = data + ((long long)b * N + j) * C;                        \
        __half* dst = y + ((long long)b * k + rank) * C;                               \
        if ((C & 7) == 0) {                                                            \
            for (int c = 0; c < C / 8; c++) ((uint4*)dst)[c] = ((const uint4*)from)[c]; \
        } else {                                                                       \
            for (int c = 0; c < C; c++) dst[c] = from[c];                              \
        }                                                                              \
        const __half* from2 = data2 + ((long long)b * N + j) * C2;                     \
        __half* dst2 = y2 + ((long long)b * k + rank) * C2;                            \
        if ((C2 & 7) == 0) {                                                           \
            for (int c = 0; c < C2 / 8; c++) ((uint4*)dst2)[c] = ((const uint4*)from2)[c]; \
        } else {                                                                       \
            for (int c = 0; c < C2; c++) dst2[c] = from2[c];                           \
        }                                                                              \
    }
#pragma push_macro("LD")
#undef LD
#define LD(p, i) __half2float((p)[i])
    CNN_TOPK_EMIT(src, N, k, kth, CNN_TOPK_COPY_ROW);
#pragma pop_macro("LD")
}

// Eight neighbouring elements a thread, loaded and stored 16 bytes at a time: the same
// activation as cnn_act_f16 (n8 = elements / 8; x and y 16-byte aligned).
extern "C" __global__ void cnn_act8_f16(const __half* x, __half* y, int n8, int act) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    union { uint4 u; __half h[8]; } in, out;
    in.u = ((const uint4*)x)[i];
    for (int c = 0; c < 8; c++) out.h[c] = __float2half(cnn_act_f(__half2float(in.h[c]), act));
    ((uint4*)y)[i] = out.u;
}

// Same-shape a + b, eight elements a thread (n8 = elements / 8; all 16-byte aligned).
extern "C" __global__ void cnn_add8_f16(const __half* a, const __half* b, __half* y, int n8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    union { uint4 u; __half h[8]; } p, q, out;
    p.u = ((const uint4*)a)[i];
    q.u = ((const uint4*)b)[i];
    for (int c = 0; c < 8; c++) out.h[c] = __float2half(__half2float(p.h[c]) + __half2float(q.h[c]));
    ((uint4*)y)[i] = out.u;
}

// cnn_binary_bcast_f16 eight neighbouring elements a thread (all on one row of the last
// axis: d3 % 8 == 0). Each operand either walks the last axis (stride 1, the other strides
// multiples of 8, read 16 bytes at a time) or holds one value across it (stride 0). The
// same float arithmetic and rounding as the generic kernel. n8 = elements / 8.
extern "C" __global__ void cnn_binary_bcast8_f16(const __half* a, const __half* b, __half* y, int n8,
                                                 int d1, int d2, int d3, int a0, int a1, int a2,
                                                 int a3, int b0, int b1, int b2, int b3, int op) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    int e = i * 8;
    int i3 = e % d3, t = e / d3, i2 = t % d2;
    t /= d2;
    int i1 = t % d1, i0 = t / d1;
    long long ia = (long long)i0 * a0 + (long long)i1 * a1 + (long long)i2 * a2 + (long long)i3 * a3;
    long long ib = (long long)i0 * b0 + (long long)i1 * b1 + (long long)i2 * b2 + (long long)i3 * b3;
    union { uint4 u; __half h[8]; } p, q, out;
    if (a3) p.u = *(const uint4*)(a + ia);
    else { __half v = a[ia]; for (int c = 0; c < 8; c++) p.h[c] = v; }
    if (b3) q.u = *(const uint4*)(b + ib);
    else { __half v = b[ib]; for (int c = 0; c < 8; c++) q.h[c] = v; }
    for (int c = 0; c < 8; c++) {
        float va = __half2float(p.h[c]), vb = __half2float(q.h[c]);
        float r = op == 0 ? va + vb : op == 1 ? va - vb : op == 2 ? va * vb : op == 3 ? va / vb
                : op == 4 ? powf(va, vb) : op == 5 ? fmaxf(va, vb) : fminf(va, vb);
        out.h[c] = __float2half(r);
    }
    ((uint4*)y)[i] = out.u;
}

// cnn_maxpool_nhwc_f16 over eight neighbouring channels a thread, 16 bytes a load; the
// same taps in the same order with the same rule. n8 = outputs / 8; the channel count and
// both channel strides are multiples of 8, x and y 16-byte aligned.
extern "C" __global__ void cnn_maxpool8_nhwc_f16(const __half* x, __half* y, int n8, int ch, int h,
                                                 int w, int ipad, int iwp, int iimg, int oh,
                                                 int ow, int opad, int owp, int oimg, int kh,
                                                 int kw, int sh, int sw, int pt, int pl,
                                                 int ics, int ocs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    int per = ch / 8, c = (i % per) * 8, t = i / per, ox = t % ow;
    t /= ow;
    int oy = t % oh, img = t / oh;
    int hs = oy * sh - pt, ws = ox * sw - pl;
    float m[8];
    for (int j = 0; j < 8; j++) m[j] = -CNN_INF;
    for (int yy = hs; yy < hs + kh; yy++) {
        if (yy < 0 || yy >= h) continue;
        for (int xx = ws; xx < ws + kw; xx++) {
            if (xx < 0 || xx >= w) continue;
            union { uint4 u; __half h[8]; } in;
            in.u = *(const uint4*)(x + (long long)img * iimg + ((long long)(yy + ipad) * iwp + xx + ipad) * ics + c);
            for (int j = 0; j < 8; j++) {
                float v = __half2float(in.h[j]);
                if (v > m[j] || v != v) m[j] = v;
            }
        }
    }
    union { uint4 u; __half h[8]; } out;
    for (int j = 0; j < 8; j++) out.h[j] = __float2half(m[j]);
    *(uint4*)(y + (long long)img * oimg + ((long long)(oy + opad) * owp + ox + opad) * ocs + c) = out.u;
}

// cnn_upsample_nhwc_f16 over eight neighbouring channels a thread, under the same
// conditions as cnn_maxpool8_nhwc_f16.
extern "C" __global__ void cnn_upsample8_nhwc_f16(const __half* x, __half* y, int n8, int ch, int h,
                                                  int w, int ipad, int iwp, int iimg, int oh,
                                                  int ow, int opad, int owp, int oimg, int sh,
                                                  int sw, int ics, int ocs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    int per = ch / 8, c = (i % per) * 8, t = i / per, ox = t % ow;
    t /= ow;
    int oy = t % oh, img = t / oh;
    *(uint4*)(y + (long long)img * oimg + ((long long)(oy + opad) * owp + ox + opad) * ocs + c) =
        *(const uint4*)(x + (long long)img * iimg + ((long long)(oy / sh + ipad) * iwp + ox / sw + ipad) * ics + c);
}

// cnn_matmul_f16 for a column count that is a multiple of 8: a thread computes 8
// neighbouring outputs of a row, reading a[kk] once and the 8 values of b's row kk in
// one 16-byte load. Each output adds the same terms in the same order. total = outputs / 8.
extern "C" __global__ void cnn_matmul8_f16(const __half* a, const __half* bm, __half* y, int total,
                                           int m, int k, int nn, int b_batched) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int per = nn / 8;
    int col = (i % per) * 8, t = i / per, row = t % m, bb = t / m;
    const __half* ar = a + ((long long)bb * m + row) * k;
    const __half* bc = bm + (b_batched ? (long long)bb * k * nn : 0) + col;
    float acc[8];
    for (int c = 0; c < 8; c++) acc[c] = 0.0f;
    for (int kk = 0; kk < k; kk++) {
        float v = __half2float(ar[kk]);
        union { uint4 u; __half h[8]; } row8;
        row8.u = *(const uint4*)(bc + (long long)kk * nn);
        for (int c = 0; c < 8; c++) acc[c] += v * __half2float(row8.h[c]);
    }
    union { uint4 u; __half h[8]; } out;
    for (int c = 0; c < 8; c++) out.h[c] = __float2half(acc[c]);
    *(uint4*)(y + (long long)t * nn + col) = out.u;
}

// Global average over a padded-NHWC image: one 256-thread block per (image, 16 channels).
// The threads split the pixels, each summing the 16 channels of its pixels, and the
// partial sums meet in shared memory; cnn_avgpool_nhwc gives each output one thread
// that walks the whole image alone.
extern "C" __global__ void cnn_gpool_nhwc_f16(const __half* x, __half* y, int ch, int h, int w,
                                              int ipad, int iwp, int iimg, int opad, int owp,
                                              int oimg, int ics, int ocs) {
    __shared__ float part[256][16];
    int groups = (ch + 15) / 16;
    int img = blockIdx.x / groups, c0 = (blockIdx.x % groups) * 16;
    int nc = ch - c0 < 16 ? ch - c0 : 16;
    int tid = threadIdx.x;
    float acc[16];
    for (int k = 0; k < 16; k++) acc[k] = 0.0f;
    const __half* base = x + (long long)img * iimg + c0;
    for (int p = tid; p < h * w; p += 256) {
        const __half* px = base + ((long long)(p / w + ipad) * iwp + p % w + ipad) * ics;
        for (int k = 0; k < nc; k++) acc[k] += __half2float(px[k]);
    }
    for (int k = 0; k < 16; k++) part[tid][k] = acc[k];
    __syncthreads();
    if (tid >= nc) return;
    float sum = 0.0f;
    for (int t = 0; t < 256; t++) sum += part[t][tid];
    y[(long long)img * oimg + ((long long)opad * owp + opad) * ocs + c0 + tid] = __float2half(sum / (h * w));
}

// Global average over a big padded-NHWC image (thousands of pixels, few channels), spread over the card:
// grid [images * ceil(ch / 64), slices of 256 pixels]; a thread takes 8 channels of a pixel (16 bytes) and
// 32 pixels at a time, the 32 pixel lanes meet in shared memory in a fixed order, and the block writes
// part[slice][image][channel] in f32. cnn_gpool_fin_f16 adds the slices in order, divides and rounds.
// ch and ics are multiples of 8, x 16-byte aligned.
extern "C" __global__ void cnn_gpool_split_f16(const __half* x, float* part, int ch, int h, int w,
                                               int ipad, int iwp, int iimg, int ics, int images, int slices) {
    __shared__ float sm[32][8][9];
    int groups = (ch + 63) / 64;
    int img = blockIdx.x / groups, c0 = (blockIdx.x % groups) * 64;
    int slice = blockIdx.y, tid = threadIdx.x, c8 = tid & 7, lane = tid >> 3;
    int c = c0 + c8 * 8;
    float acc[8];
    for (int k = 0; k < 8; k++) acc[k] = 0.0f;
    if (c < ch) {
        int p0 = slice * 256, p1 = p0 + 256 < h * w ? p0 + 256 : h * w;
        for (int p = p0 + lane; p < p1; p += 32) {
            union { uint4 u; __half hh[8]; } in;
            in.u = *(const uint4*)(x + (long long)img * iimg + ((long long)(p / w + ipad) * iwp + p % w + ipad) * ics + c);
            for (int k = 0; k < 8; k++) acc[k] += __half2float(in.hh[k]);
        }
    }
    for (int k = 0; k < 8; k++) sm[lane][c8][k] = acc[k];
    __syncthreads();
    if (tid < 64) {
        int cc8 = tid >> 3, k = tid & 7;
        float sum = 0.0f;
        for (int l = 0; l < 32; l++) sum += sm[l][cc8][k];
        int cc = c0 + cc8 * 8 + k;
        if (cc < ch) part[((long long)slice * images + img) * ch + cc] = sum;
    }
}

extern "C" __global__ void cnn_gpool_fin_f16(const float* part, __half* y, int ch, int hw, int images, int slices,
                                             int opad, int owp, int oimg, int ocs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= images * ch) return;
    int img = i / ch, c = i % ch;
    float sum = 0.0f;
    for (int s = 0; s < slices; s++) sum += part[((long long)s * images + img) * ch + c];
    y[(long long)img * oimg + ((long long)opad * owp + opad) * ocs + c] = __float2half(sum / hw);
}

// Instance normalisation of a padded-NHWC map where it lies, in three launches, so that the
// work spreads over the card whatever the map's size. 16 channels (two 16-byte loads) at a
// time; a pixel's channels are stored together and the stored width is a multiple of 8.
//
// 1: partial sums. Grid [tiles, images * groups]: a block's 256 threads take a pixel each
// and meet in shared memory; sums[(image*groups+group)*tiles + tile][16] = (sum, sum of squares).
extern "C" __global__ void cnn_instnorm_sums_f16(const __half* x, float2* sums, int h, int w,
                                                 int ipad, int iwp, int iimg, int ics,
                                                 int groups) {
    __shared__ float2 part[256][16];
    int tid = threadIdx.x, p = blockIdx.x * 256 + tid;
    int img = blockIdx.y / groups, c0 = (blockIdx.y % groups) * 16;
    union { uint4 u[2]; __half h[16]; } v;
    if (p < h * w) {
        const __half* px = x + (long long)img * iimg + ((long long)(p / w + ipad) * iwp + p % w + ipad) * ics + c0;
        v.u[0] = ((const uint4*)px)[0];
        v.u[1] = ((const uint4*)px)[1];
    } else {
        v.u[0] = make_uint4(0, 0, 0, 0);
        v.u[1] = make_uint4(0, 0, 0, 0);
    }
    for (int k = 0; k < 16; k++) { float f = __half2float(v.h[k]); part[tid][k] = make_float2(f, f * f); }
    __syncthreads();
    // halve the rows that still hold partial sums until one is left
    for (int span = 128; span > 0; span >>= 1) {
        for (int i = tid; i < span * 16; i += 256) {
            int row = i / 16, k = i % 16;
            float2 q = part[row + span][k];
            part[row][k].x += q.x;
            part[row][k].y += q.y;
        }
        __syncthreads();
    }
    if (tid < 16) sums[(long long)blockIdx.y * gridDim.x * 16 + blockIdx.x * 16 + tid] = part[0][tid];
}

// 2: per channel the mean and the factor (scale / sqrt(var + eps)). One thread per
// (image, channel slot); n = images * groups * 16. fold = (mean, gain, bias).
extern "C" __global__ void cnn_instnorm_fold_f16(const float2* sums, const __half* scale,
                                                 const __half* bias, float4* fold, int n,
                                                 int tiles, int groups, int ch, int pixels,
                                                 float eps) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int c = (i / 16 % groups) * 16 + i % 16;
    double s = 0.0, q = 0.0;
    const float2* at = sums + (long long)(i / 16) * tiles * 16 + i % 16;
    for (int t = 0; t < tiles; t++) { s += at[t * 16].x; q += at[t * 16].y; }
    double mean = s / pixels, var = q / pixels - mean * mean;
    float4 o = make_float4((float)mean, 0.0f, 0.0f, 0.0f);
    if (c < ch) {
        o.y = __half2float(scale[c]) * rsqrtf((float)(var > 0.0 ? var : 0.0) + eps);
        o.z = __half2float(bias[c]);
    }
    fold[i] = o;
}

// 3: apply. One thread per (pixel, 8 channels); n8 = images * pixels * ch / 8.
extern "C" __global__ void cnn_instnorm_apply_f16(const __half* x, const float4* fold, __half* y,
                                                  int n8, int h, int w, int ipad, int iwp,
                                                  int iimg, int ics, int opad, int owp, int oimg,
                                                  int ocs, int ch, int groups) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    int per = ch / 8, c0 = (i % per) * 8, t = i / per, p = t % (h * w), img = t / (h * w);
    const __half* px = x + (long long)img * iimg + ((long long)(p / w + ipad) * iwp + p % w + ipad) * ics + c0;
    __half* py = y + (long long)img * oimg + ((long long)(p / w + opad) * owp + p % w + opad) * ocs + c0;
    union { uint4 u; __half h[8]; } in, out;
    in.u = *(const uint4*)px;
    const float4* f = fold + (long long)img * groups * 16 + c0;
    for (int k = 0; k < 8; k++) out.h[k] = __float2half((__half2float(in.h[k]) - f[k].x) * f[k].y + f[k].z);
    *(uint4*)py = out.u;
}


// Depthwise k x k, stride 1 in x, on padded NHWC f16: a thread holds 8 channels (one 16-byte
// load a tap) and DW8_R consecutive output columns, each input column read once for all the
// outputs that use it. The sums run in the same order as dw2_body (ky, then kx, taps outside
// the image adding nothing), so the bytes are the same. Weights come tap-major, [K*K][ch]
// (eight channels a 16-byte read). Needs ch % 8 == 0 and 16-byte aligned channel strides and
// offsets (the launcher checks). A block of 256 threads covers cg = ch/8 channel groups x
// `per` = min(256/cg, ceil(out_w/DW8_R)) column groups x rows = 256/(cg*per) output rows;
// grid.x = n * ceil(out_h / rows), grid.y = ceil(ceil(out_w/DW8_R) / per).
#define DW8_R 4
template <int K>
__device__ __forceinline__ void dw8_body(const __half* x, const __half* weight, __half* y,
        const __half* bias, int ch, int h, int w, int ipad, int wp, int img, int out_h,
        int out_w, int sh, int pt, int pl, int opad, int owp, int oimg, int ics, int ocs,
        int act, int has_bias) {
    const int cg = ch >> 3;
    const int ng = (out_w + DW8_R - 1) / DW8_R;
    const int per = min(256 / cg, ng);
    const int rows = max(256 / (cg * per), 1);
    const int g = threadIdx.x % cg, t1 = threadIdx.x / cg;
    const int pxg = t1 % per, rsub = t1 / per;
    if (rsub >= rows) return;
    const int rblocks = (out_h + rows - 1) / rows;
    const int n = blockIdx.x / rblocks, oy = (blockIdx.x % rblocks) * rows + rsub;
    if (oy >= out_h) return;
    const int c = g * 8;
    const int x0 = (blockIdx.y * per + pxg) * DW8_R;
    if (x0 >= out_w) return;
    float wr[K * K][8];
    #pragma unroll
    for (int t = 0; t < K * K; t++) {
        union { uint4 u; __half2 h2[4]; } wv;
        wv.u = *(const uint4*)(weight + (long long)t * ch + c);
        #pragma unroll
        for (int e = 0; e < 4; e++) { float2 t2 = __half22float2(wv.h2[e]); wr[t][2 * e] = t2.x; wr[t][2 * e + 1] = t2.y; }
    }
    float acc[DW8_R][8];
    #pragma unroll
    for (int r = 0; r < DW8_R; r++)
        #pragma unroll
        for (int e = 0; e < 8; e++) acc[r][e] = 0.f;
    const __half* xb = x + (long long)n * img + c;
    #pragma unroll
    for (int ky = 0; ky < K; ky++) {
        int iy = oy * sh - pt + ky;
        if (iy < 0 || iy >= h) continue;
        const __half* row = xb + (long long)(iy + ipad) * wp * ics;
        #pragma unroll
        for (int j = 0; j < DW8_R + K - 1; j++) {
            int ix = x0 - pl + j;
            if (ix < 0 || ix >= w) continue;
            union { uint4 u; __half2 h2[4]; } col;
            col.u = *(const uint4*)(row + (long long)(ix + ipad) * ics);
            float f[8];
            #pragma unroll
            for (int e = 0; e < 4; e++) { float2 t2 = __half22float2(col.h2[e]); f[2 * e] = t2.x; f[2 * e + 1] = t2.y; }
            #pragma unroll
            for (int r = 0; r < DW8_R; r++) {
                int kx = j - r;
                if (kx < 0 || kx >= K) continue;
                #pragma unroll
                for (int e = 0; e < 8; e++) acc[r][e] += wr[ky * K + kx][e] * f[e];
            }
        }
    }
    float bs[8];
    #pragma unroll
    for (int e = 0; e < 8; e++) bs[e] = has_bias ? __half2float(bias[c + e]) : 0.f;
    #pragma unroll
    for (int r = 0; r < DW8_R; r++) {
        int ox = x0 + r;
        if (ox >= out_w) break;
        union { uint4 u; __half2 h2[4]; } o;
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            float a0 = acc[r][2 * e], a1 = acc[r][2 * e + 1];
            if (has_bias) {
                a0 = __half2float(__float2half(__half2float(__float2half(a0)) + bs[2 * e]));
                a1 = __half2float(__float2half(__half2float(__float2half(a1)) + bs[2 * e + 1]));
            }
            o.h2[e] = __floats2half2_rn(cnn_act_f(a0, act), cnn_act_f(a1, act));
        }
        *(uint4*)(y + (long long)n * oimg + ((long long)(oy + opad) * owp + ox + opad) * ocs + c) = o.u;
    }
}

extern "C" __global__ void __launch_bounds__(256) cnn_dwconv8_nhwc_f16(const __half* x,
        const __half* weight, __half* y, const __half* bias, int ch, int h, int w, int ipad,
        int wp, int img, int out_h, int out_w, int k, int sh, int sw, int pt, int pl, int opad,
        int owp, int oimg, int ics, int ocs, int act, int has_bias) {
    if (k == 5)
        dw8_body<5>(x, weight, y, bias, ch, h, w, ipad, wp, img, out_h, out_w, sh, pt, pl, opad, owp, oimg, ics, ocs, act, has_bias);
    else
        dw8_body<3>(x, weight, y, bias, ch, h, w, ipad, wp, img, out_h, out_w, sh, pt, pl, opad, owp, oimg, ics, ocs, act, has_bias);
}


// A 1x1 conv (no bias, no activation, C -> C channels) and the 3x3 stride-1 depthwise conv that
// reads it (OSNet's lite 3x3), in one kernel: a block takes an 8x8 tile of outputs, runs the
// 1x1 conv on the tensor cores over the 10x10 halo of pixels the depthwise conv needs (m16n8k16,
// f32 sums, rounded to f16 like the stored intermediate would be, zero outside the image as the
// depthwise conv's padding is), keeps it in shared memory and runs the depthwise conv from there
// in the same order as dw2_body (ky, kx). The intermediate never reaches memory. C = 64 or 96,
// 16-byte aligned channel strides; block 256; grid.x = tiles in x * tiles in y, grid.y = images.
#define PWDW_SR_PAD 8
__device__ __forceinline__ void pwdw_body(const __half* x, const __half* wpw, const __half* wdw,
        const __half* bias, __half* y, float* part, int C, int h, int w, int ipad, int iwp, int iimg, int ics,
        int oh, int ow, int opad, int owp, int oimg, int ocs, int act, int has_bias, int has_part) {
    __shared__ float Red[8 * 96];
    __shared__ __align__(16) __half As[112 * (96 + PWDW_SR_PAD)];
    __shared__ __align__(16) __half Ws[96 * (96 + PWDW_SR_PAD)];
    __shared__ __align__(16) __half Wd[96 * 9];
    const int SR = C + PWDW_SR_PAD;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int tiles_x = (ow + 7) >> 3;
    const int ty = blockIdx.x / tiles_x, tx = blockIdx.x % tiles_x, n = blockIdx.y;
    const int ox0 = tx * 8, oy0 = ty * 8;
    // pointwise weights [co][ci] and depthwise weights [c][9] to shared memory
    for (int e = tid; e < C * (C >> 3); e += 256) {
        int r = e / (C >> 3), c8 = (e % (C >> 3)) * 8;
        *(uint4*)(Ws + r * SR + c8) = *(const uint4*)(wpw + (long long)r * C + c8);
    }
    for (int e = tid; e < C * 9; e += 256) Wd[e] = wdw[e];
    // the input tile: 10 x 10 pixels around the 8 x 8 outputs, zero outside the image
    for (int e = tid; e < 112 * (C >> 3); e += 256) {
        int p = e / (C >> 3), c8 = (e % (C >> 3)) * 8;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (p < 100) {
            int iy = oy0 - 1 + p / 10, ix = ox0 - 1 + p % 10;
            if (iy >= 0 && iy < h && ix >= 0 && ix < w)
                v = *(const uint4*)(x + (long long)n * iimg + ((long long)(iy + ipad) * iwp + ix + ipad) * ics + c8);
        }
        *(uint4*)(As + p * SR + c8) = v;
    }
    __syncthreads();
    // the intermediate: warp w < 7 takes 16 pixels (its rows of As, read into registers first,
    // then overwritten with the f16 result)
    if (warp < 7) {
        const int KS = C >> 4, NT = C >> 3;
        unsigned a[6][4];
        #pragma unroll
        for (int ks = 0; ks < 6; ks++) {
            if (ks >= KS) break;
            const __half* ap = As + (warp * 16 + (lane & 15)) * SR + ks * 16 + (lane >> 4) * 8;
            unsigned sa = (unsigned)__cvta_generic_to_shared(ap);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                : "=r"(a[ks][0]), "=r"(a[ks][1]), "=r"(a[ks][2]), "=r"(a[ks][3]) : "r"(sa));
        }
        __syncwarp();
        float acc[12][4];
        #pragma unroll
        for (int i = 0; i < 12; i++) { acc[i][0] = 0.f; acc[i][1] = 0.f; acc[i][2] = 0.f; acc[i][3] = 0.f; }
        #pragma unroll
        for (int ks = 0; ks < 6; ks++) {
            if (ks >= KS) break;
            #pragma unroll
            for (int ni = 0; ni < 12; ni += 2) {
                if (ni >= NT) break;
                unsigned b[4];
                const __half* bp = Ws + (ni * 8 + (lane >> 4) * 8 + (lane & 7)) * SR + ks * 16 + ((lane >> 3) & 1) * 8;
                unsigned sb = (unsigned)__cvta_generic_to_shared(bp);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(sb));
                #pragma unroll
                for (int q = 0; q < 2; q++)
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(acc[ni + q][0]), "+f"(acc[ni + q][1]), "+f"(acc[ni + q][2]), "+f"(acc[ni + q][3])
                        : "r"(a[ks][0]), "r"(a[ks][1]), "r"(a[ks][2]), "r"(a[ks][3]), "r"(b[2 * q]), "r"(b[2 * q + 1]));
            }
        }
        __syncwarp();
        #pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            int p = warp * 16 + hh * 8 + (lane >> 2);
            bool in = false;
            if (p < 100) {
                int iy = oy0 - 1 + p / 10, ix = ox0 - 1 + p % 10;
                in = iy >= 0 && iy < h && ix >= 0 && ix < w;
            }
            #pragma unroll
            for (int ni = 0; ni < 12; ni++) {
                if (ni >= NT) break;
                __half2 v = in ? __floats2half2_rn(acc[ni][hh * 2], acc[ni][hh * 2 + 1]) : __floats2half2_rn(0.f, 0.f);
                *(__half2*)(As + p * SR + ni * 8 + 2 * (lane & 3)) = v;
            }
        }
    }
    __syncthreads();
    // the depthwise conv from the intermediate: a thread takes a channel pair and some pixels
    const int ncp = C >> 1, npg = 256 / ncp;
    const int cp = tid % ncp, pg = tid / ncp;
    const int c = cp * 2;
    const bool active = pg < npg;
    float s0 = 0.f, s1 = 0.f;
    float2 wr[9];
    if (active) {
    #pragma unroll
    for (int t = 0; t < 9; t++) wr[t] = make_float2(__half2float(Wd[c * 9 + t]), __half2float(Wd[(c + 1) * 9 + t]));
    }
    float b0 = 0.f, b1 = 0.f;
    if (has_bias) { b0 = __half2float(bias[c]); b1 = __half2float(bias[c + 1]); }
    for (int px = pg; active && px < 64; px += npg) {
        int ly = px >> 3, lx = px & 7;
        if (oy0 + ly >= oh || ox0 + lx >= ow) continue;
        float a0 = 0.f, a1 = 0.f;
        #pragma unroll
        for (int ky = 0; ky < 3; ky++)
            #pragma unroll
            for (int kx = 0; kx < 3; kx++) {
                // the depthwise conv skips taps outside the image; the zeroed intermediate adds nothing
                float2 f = __half22float2(*(const __half2*)(As + ((ly + ky) * 10 + lx + kx) * SR + c));
                a0 += wr[ky * 3 + kx].x * f.x;
                a1 += wr[ky * 3 + kx].y * f.y;
            }
        if (has_bias) {
            a0 = __half2float(__float2half(__half2float(__float2half(a0)) + b0));
            a1 = __half2float(__float2half(__half2float(__float2half(a1)) + b1));
        }
        __half2 ov = __floats2half2_rn(cnn_act_f(a0, act), cnn_act_f(a1, act));
        *(__half2*)(y + (long long)n * oimg + ((long long)(oy0 + ly + opad) * owp + ox0 + lx + opad) * ocs + c) = ov;
        float2 of = __half22float2(ov);
        s0 += of.x; s1 += of.y;
    }
    // this block's sum of the stored outputs, per channel (a global average pool's partial):
    // part[tile][image][channel], tiles added in order by cnn_gpool_fin_f16
    if (has_part) {
        if (active) { Red[pg * C + c] = s0; Red[pg * C + c + 1] = s1; }
        __syncthreads();
        if (tid < C) {
            float t = 0.f;
            for (int g = 0; g < npg; g++) t += Red[g * C + tid];
            part[((long long)blockIdx.x * gridDim.y + n) * C + tid] = t;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) cnn_pwdw_f16(const __half* x, const __half* wpw,
        const __half* wdw, const __half* bias, __half* y, float* part, int C, int h, int w, int ipad, int iwp,
        int iimg, int ics, int oh, int ow, int opad, int owp, int oimg, int ocs, int act,
        int has_bias, int has_part) {
    pwdw_body(x, wpw, wdw, bias, y, part, C, h, w, ipad, iwp, iimg, ics, oh, ow, opad, owp, oimg, ocs, act, has_bias, has_part);
}

extern "C" __global__ void cnn_dwconv2_nhwc_f16(const __half* x, const __half* weight, __half* y,
                                              const __half* bias, int ch, int h, int w, int ipad,
                                              int wp, int img, int out_h, int out_w, int k,
                                              int sh, int sw, int pt, int pl, int opad, int owp,
                                              int oimg, int ics, int ocs, int act, int has_bias) {
    int lane = threadIdx.x & 31, phase = threadIdx.x >> 5;
    int n = blockIdx.x / out_h, oy = blockIdx.x % out_h;
    int c = (blockIdx.y * 32 + lane) * 2;
    if (c >= ch) return;
    if (k == 5)
        dw2_body<5>(x, weight, y, bias, ch, h, w, ipad, wp, img, out_w, sh, sw, pt, pl, opad, owp, oimg, ics, ocs, act, has_bias, n, oy, c, phase);
    else
        dw2_body<3>(x, weight, y, bias, ch, h, w, ipad, wp, img, out_w, sh, sw, pt, pl, opad, owp, oimg, ics, ocs, act, has_bias, n, oy, c, phase);
}

// Crop + cv2-exact bilinear resize + place + normalize, u8 frames to
// padded-NHWC f16 model input. Byte-identical to ojas-vision's pre.rs
// (resize_bilinear_rgb8 + letterbox / OCR placement): 11-bit coefficients,
// cv2's ((b*(h>>4))>>16 + ...) + 2) >> 2 vertical, the same f32 coordinate
// math with no contraction (__fmul_rn / __fadd_rn), v/div or v*scale+shift.
// Frames are RGB8 (fmt 0) or NV12 (fmt 1: Y plane, interleaved UV plane at
// uv_off bytes; every tap converted with cv2's BT.601 fixed point,
// = pre::nv12_to_rgb8). One thread per destination pixel;
// grid = (ceil(tw*th/256), items).
// desc[i*14 ..]: frame address lo, hi, pitch (bytes/row), fmt, uv_off,
// roi x0, y0, w, h, resized w, h, left, top (placement in the tw x th canvas), 0.
__device__ __forceinline__ void cnn_tap_rgb(const unsigned char* base, int pitch, int fmt,
                                            int uv_off, int x, int y, int* rgb) {
    if (fmt == 0) {
        const unsigned char* p = base + (long long)y * pitch + (long long)x * 3;
        rgb[0] = p[0]; rgb[1] = p[1]; rgb[2] = p[2];
        return;
    }
    int yy = base[(long long)y * pitch + x];
    const unsigned char* uv = base + uv_off + (long long)(y >> 1) * pitch + (x & ~1);
    int u = (int)uv[0] - 128, v = (int)uv[1] - 128;
    int yv = (yy - 16 > 0 ? yy - 16 : 0) * 1220542;
    int r = (yv + (1 << 19) + 1673527 * v) >> 20;
    int g = (yv + (1 << 19) - 852492 * v - 409993 * u) >> 20;
    int b = (yv + (1 << 19) + 2116026 * u) >> 20;
    rgb[0] = r < 0 ? 0 : (r > 255 ? 255 : r);
    rgb[1] = g < 0 ? 0 : (g > 255 ? 255 : g);
    rgb[2] = b < 0 ? 0 : (b > 255 ? 255 : b);
}

// NV12 (or RGB8) frame -> packed RGB8, every `step`-th pixel (1 = full size),
// with the crop kernel's cv2 BT.601 fixed point: the host copy of a device
// frame for CPU consumers (tracker appearance, evidence crops). desc = the
// crop descriptor's first 5 words [ptr_lo, ptr_hi, pitch, fmt, uv_off].
// grid = (ceil(ow*oh/256)), block = 256.
extern "C" __global__ void cnn_frame_rgb8(const unsigned* desc, unsigned char* out, int ow, int oh, int step) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= ow * oh) return;
    const unsigned char* base = (const unsigned char*)(((unsigned long long)desc[1] << 32) | desc[0]);
    int rgb[3];
    cnn_tap_rgb(base, desc[2], desc[3], desc[4], (p % ow) * step, (p / ow) * step, rgb);
    out[p * 3] = rgb[0]; out[p * 3 + 1] = rgb[1]; out[p * 3 + 2] = rgb[2];
}

extern "C" __global__ void cnn_crop_resize_u8(const unsigned* desc, __half* y, int tw, int th,
                                            int pad, int wp, int img, int cs, float div,
                                            float s0, float s1, float s2, float b0, float b1, float b2,
                                            float f0, float f1, float f2, int swap_rb) {
    // per-channel normalisation: u/div (div > 0) or u·s + b; the fill is already normalised
    const float scale[3] = {s0, s1, s2}, shift[3] = {b0, b1, b2}, fill[3] = {f0, f1, f2};
    int item = blockIdx.y;
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= tw * th) return;
    int dx = p % tw, dy = p / tw;
    const unsigned* d = desc + item * 14;
    const unsigned char* base = (const unsigned char*)(((unsigned long long)d[1] << 32) | d[0]);
    int pitch = d[2], fmt = d[3], uv_off = d[4], rx0 = d[5], ry0 = d[6], rw = d[7], rh = d[8];
    int nw = d[9], nh = d[10], left = d[11], top = d[12];
    __half* out = y + (long long)item * img + ((long long)(dy + pad) * wp + dx + pad) * cs;
    int ox = dx - left, oy = dy - top;
    if (ox < 0 || ox >= nw || oy < 0 || oy >= nh) {
        for (int c = 0; c < 3; c++) out[swap_rb ? 2 - c : c] = __float2half(fill[c]);
        return;
    }
    int u[3];
    if (rw == nw && rh == nh) {
        cnn_tap_rgb(base, pitch, fmt, uv_off, rx0 + ox, ry0 + oy, u);
    } else {
        // x taps
        float scx = (float)rw / (float)nw;
        float fx = __fsub_rn(__fmul_rn(__fadd_rn((float)ox, 0.5f), scx), 0.5f);
        int sx = (int)floorf(fx);
        fx = __fsub_rn(fx, (float)sx);
        if (sx < 0) { sx = 0; fx = 0.f; }
        if (sx >= rw - 1) { sx = rw - 2; fx = 1.f; }
        if (sx < 0) sx = 0;
        int a1 = (int)roundf(__fmul_rn(fx, 2048.f)), a0 = 2048 - a1;
        int sx1 = sx + 1 < rw - 1 ? sx + 1 : rw - 1;
        // y taps
        float scy = (float)rh / (float)nh;
        float fy = __fsub_rn(__fmul_rn(__fadd_rn((float)oy, 0.5f), scy), 0.5f);
        int sy = (int)floorf(fy);
        fy = __fsub_rn(fy, (float)sy);
        if (sy < 0) { sy = 0; fy = 0.f; }
        if (sy >= rh - 1) { sy = rh - 2; fy = 1.f; }
        if (sy < 0) sy = 0;
        int b1 = (int)roundf(__fmul_rn(fy, 2048.f)), b0 = 2048 - b1;
        int sy1 = sy + 1 < rh - 1 ? sy + 1 : rh - 1;
        int t00[3], t01[3], t10[3], t11[3];
        cnn_tap_rgb(base, pitch, fmt, uv_off, rx0 + sx, ry0 + sy, t00);
        cnn_tap_rgb(base, pitch, fmt, uv_off, rx0 + sx1, ry0 + sy, t01);
        cnn_tap_rgb(base, pitch, fmt, uv_off, rx0 + sx, ry0 + sy1, t10);
        cnn_tap_rgb(base, pitch, fmt, uv_off, rx0 + sx1, ry0 + sy1, t11);
        for (int c = 0; c < 3; c++) {
            int h0 = a0 * t00[c] + a1 * t01[c];
            int h1 = a0 * t10[c] + a1 * t11[c];
            int v = ((b0 * (h0 >> 4)) >> 16) + ((b1 * (h1 >> 4)) >> 16);
            int w = (v + 2) >> 2;
            u[c] = w < 0 ? 0 : (w > 255 ? 255 : w);
        }
    }
    for (int c = 0; c < 3; c++) {
        float f = div > 0.f ? __fdiv_rn((float)u[c], div) : __fadd_rn(__fmul_rn((float)u[c], scale[c]), shift[c]);
        out[swap_rb ? 2 - c : c] = __float2half(f);
    }
}

// Detector score filter on a channels-first head [N, 4+nc, A] (f16): an anchor
// survives when its best allowed class score (strict >, from -1, the yolo::decode
// rule) is >= conf. Survivors are appended per image (atomic slot) as their anchor
// index plus the 4+nc column; the host sorts by anchor and runs the CPU decode on
// just those columns.
// cmask: class bitmask words (bit c = allowed). Grid = (ceil(A/256), N).
extern "C" __global__ void cnn_det_filter_f16(const __half* head, const unsigned* cmask,
                                            unsigned* count, unsigned* idx, __half* cols,
                                            int rows, int anchors, int cap, float conf) {
    int a = blockIdx.x * blockDim.x + threadIdx.x, n = blockIdx.y;
    if (a >= anchors) return;
    const __half* h = head + (long long)n * rows * anchors + a;
    float best = -1.0f;
    for (int c = 0; c < rows - 4; c++) {
        float v = __half2float(h[(long long)(4 + c) * anchors]);
        if (v > best && ((cmask[c >> 5] >> (c & 31)) & 1u)) best = v;
    }
    if (best < conf) return;
    unsigned slot = atomicAdd(count + n, 1u);
    if (slot >= (unsigned)cap) return;
    idx[(long long)n * cap + slot] = a;
    __half* o = cols + ((long long)n * cap + slot) * rows;
    for (int r = 0; r < rows; r++) o[r] = h[(long long)r * anchors];
}

// Multi-scale deformable attention in one kernel (`ojas-vision`'s `deform`): for every
// (item * head, query, channel) the bilinear samples of up to four levels of the value, in
// the arithmetic of `cnn_grid_sample` (f32 corners, rounded to f16 as that step stores
// them), times the attention weight (rounded to f16 as the product step stores it), summed
// in f32 in point order and rounded as `cnn_reduce_last` does. The value is read where it
// lies, [item, token, head * dim + channel], the tokens of the levels one after the other:
// the channels of a warp are 64 contiguous bytes at every corner. Writes [item, query,
// head * dim + channel]. grid [item * heads, query, point, 2], wt [item * heads, query, point];
// n = items * heads * queries * dim; levels with no points are 0 0 0.
__device__ __forceinline__ float cnn_deform_level(const __half* v, long long base, int C, long long off, int H, int W,
                                                  const __half* gp, const __half* wp, int k0, int np, float sum) {
    for (int j = 0; j < np; j++) {
        int k = k0 + j;
        float ix = ((__half2float(gp[2 * k]) + 1.0f) * W - 1.0f) / 2.0f;
        float iy = ((__half2float(gp[2 * k + 1]) + 1.0f) * H - 1.0f) / 2.0f;
        float fx = floorf(ix), fy = floorf(iy);
        int x0 = (int)fx, y0 = (int)fy, x1 = x0 + 1, y1 = y0 + 1;
        float nw = (x1 - ix) * (y1 - iy), ne = (ix - x0) * (y1 - iy);
        float sw = (x1 - ix) * (iy - y0), se = (ix - x0) * (iy - y0);
        bool vx0 = x0 >= 0 && x0 < W, vx1 = x1 >= 0 && x1 < W, vy0 = y0 >= 0 && y0 < H, vy1 = y1 >= 0 && y1 < H;
        float acc = 0.0f;
        if (vx0 && vy0) acc += __half2float(v[base + (off + (long long)y0 * W + x0) * C]) * nw;
        if (vx1 && vy0) acc += __half2float(v[base + (off + (long long)y0 * W + x1) * C]) * ne;
        if (vx0 && vy1) acc += __half2float(v[base + (off + (long long)y1 * W + x0) * C]) * sw;
        if (vx1 && vy1) acc += __half2float(v[base + (off + (long long)y1 * W + x1) * C]) * se;
        __half s = __float2half(acc);
        __half m = __float2half(__half2float(s) * __half2float(wp[k]));
        sum += __half2float(m);
    }
    return sum;
}

extern "C" __global__ void cnn_deform_attn_f16(const __half* v, const __half* grid, const __half* wt, __half* y,
                                             int n, int heads, int dim, int Q, int S,
                                             int h0, int w0, int p0, int h1, int w1, int p1,
                                             int h2, int w2, int p2, int h3, int w3, int p3) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int c = i % dim, t = i / dim, qq = t % Q, bh = t / Q, b = bh / heads, hd = bh % heads;
    int C = heads * dim, P = p0 + p1 + p2 + p3;
    const __half* gp = grid + ((long long)bh * Q + qq) * P * 2;
    const __half* wp = wt + ((long long)bh * Q + qq) * P;
    long long base = (long long)b * S * C + hd * dim + c;
    float sum = 0.0f;
    long long off = 0;
    sum = cnn_deform_level(v, base, C, off, h0, w0, gp, wp, 0, p0, sum);
    off += (long long)h0 * w0;
    sum = cnn_deform_level(v, base, C, off, h1, w1, gp, wp, p0, p1, sum);
    off += (long long)h1 * w1;
    sum = cnn_deform_level(v, base, C, off, h2, w2, gp, wp, p0 + p1, p2, sum);
    off += (long long)h2 * w2;
    sum = cnn_deform_level(v, base, C, off, h3, w3, gp, wp, p0 + p1 + p2, p3, sum);
    y[((long long)b * Q + qq) * C + hd * dim + c] = __float2half(sum);
}

@CONV_KERNELS@
"#;

const HEADER: &str = r#"
#define CNN_INF (1.0f / 0.0f)
#define CNN_FLT_MAX 3.402823466e+38f
"#;

const F32: (&str, &str, &str) = ("float", "", "#define LD(p, i) ((p)[i])\n#define ST(p, i, v) ((p)[i] = (v))\n");
const F16: (&str, &str, &str) = (
    "__half",
    "_f16",
    "#define LD(p, i) __half2float((p)[i])\n#define ST(p, i, v) ((p)[i] = __float2half(v))\n",
);

const CONV_HEAD: &str = r#"extern "C" __global__ void @NAME@(const __half* xp, const unsigned* wpk, __half* y,
                                      const int* tpo, const int* tpy, const __half* bias,
                                      int img, int row_step, int rowlen, int out_c,
                                      int opix, int c16, int npix, int nimg, int lg,
                                      int oimg, int cin, int pstride, int act,
                                      int has_bias) {
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, R = lane >> 2, Q = lane & 3;
    int ng = 1 << lg, tpb = 8 >> lg;
    int tpi = (opix + npix - 1) / npix;
    int T = blockIdx.x * tpb + (warp >> lg);
    int n = T / tpi, t = T % tpi, p0 = t * npix;
    int g = blockIdx.y * ng + (warp & (ng - 1));
    int oc_base = g * 16;
    int live = n < nimg && oc_base < out_c;
    const __half* xb = xp + (long long)(live ? n : 0) * img;
    __shared__ int sPo[8 * 64];
    __shared__ int sPy[8 * 64];
    for (int idx = tid; idx < tpb * 64; idx += 256) {
        long long tr = (long long)((blockIdx.x * tpb + (idx >> 6)) % tpi) * 64 + (idx & 63);
        sPo[idx] = tpo[tr];
        sPy[idx] = tpy[tr];
    }
    __syncthreads();
    int tb = (warp >> lg) * 64;
    int po[8];
    #pragma unroll
    for (int tt = 0; tt < 8; tt++) po[tt] = sPo[tb + tt * 8 + R] + 2 * Q;
    float acc[32];
    #pragma unroll
    for (int i = 0; i < 32; i++) acc[i] = 0.f;
    int cend = live ? c16 : 0;
    for (int c = 0; c < cend; c++) {
        const unsigned* wa = wpk + ((long long)(g * c16 + c) * 32 + lane) * 4;
        unsigned a0 = wa[0], a1 = wa[1], a2 = wa[2], a3 = wa[3];
        // tap chunk -> (ky, kx, ic); pixels are pstride apart (a channel slice
        // of a wider buffer when pstride > cin, which needs cin % 16 == 0)
        int j0 = c * 16, ky = j0 / rowlen, jr = j0 - ky * rowlen, kx = jr / cin;
        int roff = ky * row_step + kx * pstride + (jr - kx * cin);
        #pragma unroll
        for (int tt = 0; tt < 8; tt++) {
            const unsigned* wb = (const unsigned*)(xb + po[tt] + roff);
            unsigned b0 = wb[0], b1 = wb[4];
            float c0f = 0, c1f = 0, c2f = 0, c3f = 0;
            asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(c0f), "+f"(c1f), "+f"(c2f), "+f"(c3f)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            acc[tt * 4 + 0] += c0f; acc[tt * 4 + 1] += c1f;
            acc[tt * 4 + 2] += c2f; acc[tt * 4 + 3] += c3f;
        }
    }
"#;

const CONV_TAIL_SPLIT: &str = r#"    if (live) {
        __half* yb = y + (long long)n * oimg;
        #pragma unroll
        for (int tt = 0; tt < 8; tt++) {
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                int oc = oc_base + (l >> 1) * 8 + R;
                int off = tt * 8 + 2 * Q + (l & 1);
                if (oc < out_c && off < npix && p0 + off < opix)
                    yb[sPy[tb + off] + oc] = __float2half(acc[tt * 4 + l]);
            }
        }
    }
}
"#;

const CONV_TAIL_FUSED: &str = r#"    __shared__ __half sAcc[8][64][18];
    #pragma unroll
    for (int tt = 0; tt < 8; tt++) {
        #pragma unroll
        for (int l = 0; l < 4; l++)
            sAcc[warp][tt * 8 + 2 * Q + (l & 1)][(l >> 1) * 8 + R] = __float2half(acc[tt * 4 + l]);
    }
    __syncwarp();
    if (live) {
        __half* yb = y + (long long)n * oimg;
        for (int idx = lane; idx < 16 * 64; idx += 32) {
            int row = idx & 15, col = idx >> 4;
            int oc = oc_base + row;
            if (oc < out_c && col < npix && p0 + col < opix) {
                float v = __half2float(sAcc[warp][col][row]);
                if (has_bias) v = __half2float(__float2half(v + __half2float(bias[oc])));
                v = act == CNN_ACT_FLOOR ? fmaxf(v, __half2float(bias[out_c + oc])) : cnn_act_f(v, act);
                yb[sPy[tb + col] + oc] = __float2half(v);
            }
        }
    }
}
"#;

/// The direct conv entries: one main loop, two epilogues.
fn conv_kernels() -> String {
    format!(
        "{}{}\n{}{}",
        CONV_HEAD.replace("@NAME@", "cnn_conv_f16"),
        CONV_TAIL_SPLIT,
        CONV_HEAD.replace("@NAME@", "cnn_conv_fused_f16"),
        CONV_TAIL_FUSED
    )
}

/// A source holding one convolution entry with its geometry compiled in (`conv_spec`): the
/// generic text of `kind`, its signature unchanged, the named arguments overwritten by
/// literals before the first statement, so the compiler folds them and the launch is the
/// generic one's.
/// What a generated kernel starts with: the fp16 intrinsics and the activations as the
/// family's own kernels compute them.
pub fn generated_prelude() -> String {
    let from = BODY.find("__device__ __forceinline__ float cnn_act_f(").expect("cnn_act_f");
    let to = from + BODY[from..].find("\n}\n").expect("end of cnn_act_f") + 3;
    format!("{}\n{HEADER}{}", super::prelude::PRELUDE, &BODY[from..to])
}

pub(crate) fn spec_source(kind: SpecKind, fixed: &[(&str, u32)]) -> String {
    let (shared, _) = split_shared(BODY);
    let set: String = fixed.iter().map(|(n, v)| format!("    {n} = (int){v}u;\n")).collect();
    let mut out = format!("{}\n{HEADER}{shared}", super::prelude::PRELUDE);
    match kind {
        SpecKind::Direct { fused } => {
            let (name, tail) = if fused { ("cnn_conv_fused_f16", CONV_TAIL_FUSED) } else { ("cnn_conv_f16", CONV_TAIL_SPLIT) };
            let head = CONV_HEAD.replace("@NAME@", name);
            let head = head.replacen(") {\n", &format!(") {{\n{set}"), 1);
            out.push_str(&head);
            out.push_str(tail);
        }
        SpecKind::Igemm { bm, bn, stages, bk, mw, acc16 } => {
            // the template and then the one entry of this N tile
            let from = BODY_F16.find("#define G1_BK").expect("igemm template");
            let to = BODY_F16.find("// entries: N tile").expect("igemm entries");
            // with K known the compiler unrolls the whole K loop for some shapes, which
            // costs registers (and a resident block); keep the generic kernel's loop
            let k_loop = "    for (int kt = 0; kt < nk; kt++) {";
            let template = &BODY_F16[from..to];
            assert!(template.contains(k_loop), "igemm K loop");
            out.push_str(&template.replace(k_loop, &format!("    #pragma unroll 1\n{k_loop}")));
            let name = igemm_entry(bm, bn, bk, stages, mw);
            let threads = igemm_threads(bm, mw);
            // the default K step is left out, so that this entry is the generic one's text
            let wide = match (bk, mw) {
                _ if acc16 => format!(", {bk}, {mw}, true"),
                (32, 2) => String::new(),
                (_, 2) => format!(", {bk}"),
                _ => format!(", {bk}, {mw}"),
            };
            let call = if mw == 4 { format!("cnn_igemm_tn_body<{acc16}>") } else { format!("cnn_igemm_body<{bm}, {bn}, {stages}{wide}>") };
            out.push_str(&format!(
                "extern \"C\" __global__ void __launch_bounds__({threads}, 1) {name}(const __half* x, const __half* w, __half* y,\n    \
                 const int* xoff, const int* yoff, const int* toff, const __half* bias, int M, int N, int K, int kpad,\n    \
                 int opix, int iimg, int oimg, int cin, int ntaps, int act, int has_bias) {{\n{set}    \
                 {call}(x, w, y, xoff, yoff, toff, bias, M, N, K, kpad, opix, iimg, oimg, cin, ntaps, act, has_bias);\n}}\n"
            ));
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SpecKind {
    Direct { fused: bool },
    Igemm { bm: u16, bn: u16, stages: u16, bk: u16, mw: u16, acc16: bool },
}

/// Threads of a tiled implicit-GEMM block: a warp per `mw` x 16 rows, two across n.
pub(crate) fn igemm_threads(bm: u16, mw: u16) -> u16 {
    bm / (mw * 16) * 64
}

/// The grid of a tiled implicit GEMM of `m` rows and `n` columns in `bm` x `bn` tiles; the
/// kernel reads it back by the same rule.
pub(crate) fn igemm_grid(m: usize, n: usize, bm: u16, bn: u16) -> [u32; 3] {
    let (rows, columns) = (m.div_ceil(bm as usize), n.div_ceil(bn as usize));
    // a grid's second dimension holds 16 bits
    if m > n && rows <= 0xffff { [columns as u32, rows as u32, 1] } else { [rows as u32, columns as u32, 1] }
}

/// The `cnn_cv` entry of a tile `bm` x `bn` over `bm / 32` x `bn / 64` warps, `stages` of load, sums of 128
/// inputs in f16 (`half`) or in f32, and whether it writes the f32 parts of a split K.
pub(crate) fn cv_entry(bm: u16, bn: u16, stages: u16, half: bool, split: bool) -> String {
    format!("cnn_cv{bm}x{bn}s{stages}{}{}_f16", if half { "h" } else { "f" }, if split { "p" } else { "" })
}

/// The tiles `cv_entry` has: `(bm, bn, stages)`.
pub(crate) const CV_TILES: [(u16, u16, u16); 9] =
    [(256, 64, 3), (128, 128, 3), (128, 128, 4), (128, 64, 3), (128, 64, 4), (64, 128, 3), (64, 128, 4), (64, 64, 3), (64, 64, 4)];

/// The tiled implicit-GEMM entry with an M x N tile of `bm` x `bn`, a K step of `bk` and
/// `stages` load stages, `mw` m16 rows to a warp (2, or 1).
pub(crate) fn igemm_entry(bm: u16, bn: u16, bk: u16, stages: u16, mw: u16) -> String {
    if mw == 1 {
        return format!("cnn_igemm{bm}m{bn}k{bk}s{stages}w16_f16");
    }
    match (bm, bk, stages) {
        (128, 32, 2) => format!("cnn_igemm{bn}x2_f16"),
        (_, 32, 2) => format!("cnn_igemm{bm}m{bn}x2_f16"),
        _ => format!("cnn_igemm{bm}m{bn}k{bk}s{stages}_f16"),
    }
}

/// The two per-precision copies of `body`, each framed by its own LD/ST macros.
/// Precision-independent helpers (everything before the first entry) are emitted once.
pub fn expand(body: &str) -> String {
    let (shared, templ) = split_shared(body);
    let mut out = String::from(HEADER);
    out.push_str(shared);
    for (ty, suf, macros) in [F32, F16] {
        out.push_str(macros);
        out.push_str(&templ.replace("@T@", ty).replace("@S@", suf));
        out.push_str("#undef LD\n#undef ST\n");
    }
    out.push_str(&BODY_F16.replace("@CONV_KERNELS@", &conv_kernels()));
    out
}

/// Split at the first `extern "C"`: everything before it is shared helpers.
fn split_shared(body: &str) -> (&str, &str) {
    let at = body.find("extern \"C\"").unwrap_or(0);
    body.split_at(at)
}

/// Canonical entry names registered from this family.
pub const NAMES: &[&str] = &[
    "cnn_bias_act", "cnn_bias_act_f16",
    "cnn_bias_act_nhwc", "cnn_bias_act_nhwc_f16",
    "cnn_act", "cnn_act_f16",
    "cnn_add", "cnn_add_f16",
    "cnn_axis_copy", "cnn_axis_copy_f16",
    "cnn_axis_strided", "cnn_axis_strided_f16",
    "cnn_upsample_nearest", "cnn_upsample_nearest_f16",
    "cnn_maxpool", "cnn_maxpool_f16",
    "cnn_softmax", "cnn_softmax_f16",
    "cnn_dwconv", "cnn_dwconv_f16",
    "cnn_dwconv_nhwc", "cnn_dwconv_nhwc_f16",
    "cnn_maxpool_nhwc", "cnn_maxpool_nhwc_f16",
    "cnn_avgpool_nhwc", "cnn_avgpool_nhwc_f16",
    "cnn_gpool_nhwc_f16",
    "cnn_gpool_split_f16", "cnn_gpool_fin_f16",
    "cnn_matmul8_f16",
    "cnn_act8_f16",
    "cnn_add8_f16",
    "cnn_binary_bcast8_f16",
    "cnn_maxpool8_nhwc_f16",
    "cnn_upsample8_nhwc_f16",
    "cnn_instnorm_sums_f16",
    "cnn_instnorm_fold_f16",
    "cnn_instnorm_apply_f16",
    "cnn_topk_gather16_f16", "cnn_topk_gather2_f16",
    "cnn_conv_deep_f16",
    "cnn_conv_deep8_f16",
    "cnn_conv_deepmma_f16", "cnn_conv_deepmma_fin_f16",
    "cnn_scale_ch_nhwc", "cnn_scale_ch_nhwc_f16",
    "cnn_gate_add_nhwc", "cnn_gate_add_nhwc_f16",
    "cnn_matmul_act", "cnn_matmul_act_f16",
    "cnn_reduce_long_f16",
    "cnn_upsample_nhwc", "cnn_upsample_nhwc_f16",
    "cnn_nhwc_to_nchw", "cnn_nhwc_to_nchw_f16",
    "cnn_nchw_to_nhwc", "cnn_nchw_to_nhwc_f16",
    "cnn_add_nhwc", "cnn_add_nhwc_f16",
    "cnn_add_act_nhwc", "cnn_add_act_nhwc_f16",
    "cnn_act_nhwc", "cnn_act_nhwc_f16",
    "cnn_binary_bcast", "cnn_binary_bcast_f16",
    "cnn_permute", "cnn_permute_f16",
    "cnn_matmul", "cnn_matmul_f16",
    "cnn_layernorm", "cnn_layernorm_f16",
    "cnn_grid_sample", "cnn_grid_sample_f16",
    "cnn_deform_conv", "cnn_deform_conv_f16",
    "cnn_pad4", "cnn_pad4_f16",
    "cnn_scale_shift_nhwc", "cnn_scale_shift_nhwc_f16",
    "cnn_scale_shift", "cnn_scale_shift_f16",
    "cnn_reduce_last", "cnn_reduce_last_f16",
    "cnn_topk_last", "cnn_topk_last_f16",
    "cnn_topk_small", "cnn_topk_small_f16",
    "cnn_topk_gather", "cnn_topk_gather_f16",
    "cnn_layernorm_warp", "cnn_layernorm_warp_f16",
    "cnn_softmax_rows", "cnn_softmax_rows_f16",
    "cnn_conv_f16",
    "cnn_conv_fused_f16",
    "cnn_zero_pad_f16", "cnn_igemm128x2_f16", "cnn_igemm64x2_f16", "cnn_igemm32x2_f16", "cnn_igemm64m64x2_f16",
    "cnn_igemm64m32x2_f16", "cnn_igemm32m64x2_f16", "cnn_igemm32m32x2_f16",
    "cnn_igemm32m32k32s2w16_f16", "cnn_igemm32m32k32s3w16_f16", "cnn_igemm32m32k64s2w16_f16", "cnn_igemm16m32k32s2w16_f16", "cnn_igemm16m32k32s3w16_f16", "cnn_igemm16m32k64s2w16_f16",
    "cnn_igemm128m32k32s3_f16", "cnn_igemm128m32k64s2_f16", "cnn_igemm128m32k64s4_f16", "cnn_igemm64m32k32s3_f16", "cnn_igemm64m32k64s2_f16",
    "cnn_igemm64m32k64s5_f16", "cnn_igemm32m32k32s3_f16", "cnn_igemm32m32k64s2_f16", "cnn_igemm32m32k64s5_f16",
    "cnn_cv256x64s3f_f16", "cnn_cv256x64s3fp_f16", "cnn_cv256x64s3h_f16", "cnn_cv256x64s3hp_f16", "cnn_cv128x128s3f_f16", "cnn_cv128x128s3fp_f16", "cnn_cv128x128s3h_f16", "cnn_cv128x128s3hp_f16", "cnn_cv128x128s4f_f16", "cnn_cv128x128s4fp_f16", "cnn_cv128x128s4h_f16", "cnn_cv128x128s4hp_f16", "cnn_cv128x64s3f_f16", "cnn_cv128x64s3fp_f16", "cnn_cv128x64s3h_f16", "cnn_cv128x64s3hp_f16", "cnn_cv128x64s4f_f16", "cnn_cv128x64s4fp_f16", "cnn_cv128x64s4h_f16", "cnn_cv128x64s4hp_f16", "cnn_cv64x128s3f_f16", "cnn_cv64x128s3fp_f16", "cnn_cv64x128s3h_f16", "cnn_cv64x128s3hp_f16", "cnn_cv64x128s4f_f16", "cnn_cv64x128s4fp_f16", "cnn_cv64x128s4h_f16", "cnn_cv64x128s4hp_f16", "cnn_cv64x64s3f_f16", "cnn_cv64x64s3fp_f16", "cnn_cv64x64s3h_f16", "cnn_cv64x64s3hp_f16", "cnn_cv64x64s4f_f16", "cnn_cv64x64s4fp_f16", "cnn_cv64x64s4h_f16", "cnn_cv64x64s4hp_f16", "cnn_cv_fin_f16",
    "cnn_dwconv2_nhwc_f16", "cnn_dwconv8_nhwc_f16", "cnn_pwdw_f16", "cnn_deform_attn_f16",
    "cnn_crop_resize_u8", "cnn_frame_rgb8",
    "cnn_det_filter_f16",
];
