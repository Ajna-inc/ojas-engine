//! Elementwise kernels of the RRDB upscalers (`crate::esrgan`), over f16 volumes read through
//! views as in `vae`: the element offset of pixel (0, 0) and the steps of a row and a pixel.
//! Channels are in runs of 8. `ojas_diffusion::esrgan` is the reference.
//!
//! | entry        | buffers      | scalars                                                        |
//! |--------------|--------------|----------------------------------------------------------------|
//! | `esr_lrelu`  | y            | total, h, w, cv, yb, yy, yx, slope                             |
//! | `esr_axpby`  | dst, a, b    | total, h, w, cv, db, dy, dx, ab, ay, ax, bb, by, bx, scale     |
//!
//! `esr_axpby` computes `dst = a * scale + b` and may run in place on `a` or `b`.
pub const BODY: &str = r#"
union Esr8 { uint4 u; __half h[8]; };

extern "C" __global__ void esr_lrelu(__half* y, int total, int h, int w, int cv, int yb, int yy, int yx, float slope) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int k = i % cv, p = i / cv, px = p % w, py = p / w % h;
    __half* to = y + (long long)yb + (long long)py * yy + (long long)px * yx + k * 8;
    Esr8 a;
    a.u = *(const uint4*)to;
    #pragma unroll
    for (int j = 0; j < 8; j++) { float v = __half2float(a.h[j]); a.h[j] = __float2half(v < 0.0f ? v * slope : v); }
    *(uint4*)to = a.u;
}

extern "C" __global__ void esr_axpby(__half* dst, const __half* a, const __half* b, int total, int h, int w, int cv,
    int db, int dy, int dx, int ab, int ay, int ax, int bb, int by, int bx, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int k = i % cv, p = i / cv, px = p % w, py = p / w % h;
    Esr8 u, v;
    u.u = *(const uint4*)(a + (long long)ab + (long long)py * ay + (long long)px * ax + k * 8);
    v.u = *(const uint4*)(b + (long long)bb + (long long)py * by + (long long)px * bx + k * 8);
    #pragma unroll
    for (int j = 0; j < 8; j++) u.h[j] = __float2half(__half2float(u.h[j]) * scale + __half2float(v.h[j]));
    *(uint4*)(dst + (long long)db + (long long)py * dy + (long long)px * dx + k * 8) = u.u;
}
"#;

pub const NAMES: &[&str] = &["esr_lrelu", "esr_axpby"];
