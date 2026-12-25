//! Host-side planning for `cnn_conv_f16` (see `kernels/cnn.rs` for the kernel
//! contract): padded NHWC geometry, the lane-register weight packing, per-tile
//! pixel tables and the launch grid.
//!
//! Storage contract: the input of a k×k, pad-p convolution is an NHWC image
//! padded by `p` on every side plus `spare_cols()` extra zero columns on the
//! right (the "phantom" kernel columns that round `kw·C` up to a multiple of
//! 16 read them; their weights are zero). Output goes into an NHWC image with
//! its own padding `out_pad` (so the next layer can read it in place).

use anyhow::{Context, bail, ensure, Result};
use ojas_core::{Device, KernelRuntime};

use crate::kernels::cnn;
use crate::{CuBuf, CudaGpu};

/// Pixels per tile (8 multiply groups of 8).
pub const NPIX: usize = 64;

pub use ojas_core::conv::{ConvGeom, Storage};

/// Weights `[cout, cin, kh, kw]` (NCHW order, f32) → lane register words for
/// output-row groups of 16, patch chunks of 16, 32 lanes, 4 words each.
/// Row groups are padded to a power-of-two multiple so every launch block's
/// groups exist.
pub fn pack_weights(geom: &ConvGeom, w: &[f32]) -> Result<Vec<u32>> {
    let kwe = geom.kw_eff().ok_or_else(|| anyhow::anyhow!("cin {} needs channel padding", geom.cin))?;
    let (kh, kw, cin, cout) = (geom.kh, geom.kw, geom.cin, geom.cout);
    ensure!(w.len() == cout * cin * kh * kw, "weight length {} != {}", w.len(), cout * cin * kh * kw);
    let c16 = geom.patch_len() / 16;
    let groups = packed_groups(cout);
    // KRSC patch order with phantom columns: j = (ky*kwe + kx)*cin + ic
    let bits = |r: usize, j: usize| -> u32 {
        if r >= cout {
            return 0;
        }
        let (kyx, ic) = (j / cin, j % cin);
        let (ky, kx) = (kyx / kwe, kyx % kwe);
        if kx >= kw {
            return 0;
        }
        half::f16::from_f32(w[((r * cin + ic) * kh + ky) * kw + kx]).to_bits() as u32
    };
    let mut out = vec![0u32; groups * c16 * 32 * 4];
    for g in 0..groups {
        for c in 0..c16 {
            for lane in 0..32 {
                let (r, q) = (lane / 4, lane % 4);
                let (r0, r1) = (g * 16 + r, g * 16 + r + 8);
                let (k0, k1) = (c * 16 + 2 * q, c * 16 + 8 + 2 * q);
                let o = ((g * c16 + c) * 32 + lane) * 4;
                out[o] = bits(r0, k0) | bits(r0, k0 + 1) << 16;
                out[o + 1] = bits(r1, k0) | bits(r1, k0 + 1) << 16;
                out[o + 2] = bits(r0, k1) | bits(r0, k1 + 1) << 16;
                out[o + 3] = bits(r1, k1) | bits(r1, k1 + 1) << 16;
            }
        }
    }
    Ok(out)
}

fn packed_groups(cout: usize) -> usize {
    let g = cout.div_ceil(16);
    let ng = g.next_power_of_two().min(8);
    g.div_ceil(ng) * ng
}


/// 16-row output groups a block of the direct kernel holds, as a power of two.
fn group_bits(cout: usize) -> usize {
    cout.div_ceil(16).next_power_of_two().min(8).trailing_zeros() as usize
}

/// The constants of a direct conv launch over `n` images, in argument order.
fn direct_consts(geom: &ConvGeom, input: &Storage, output: &Storage, n: usize, act: u32, has_bias: bool) -> [u32; 14] {
    let (oh, ow) = geom.out_hw();
    [
        input.img(),
        input.wp() * input.cs,
        geom.kw_eff().unwrap() * geom.cin,
        geom.cout,
        oh * ow,
        geom.patch_len() / 16,
        NPIX,
        n,
        group_bits(geom.cout),
        output.img(),
        geom.cin,
        input.cs,
        act as usize,
        has_bias as usize,
    ]
    .map(|c| c as u32)
}

/// The constants of a tiled-GEMM conv launch over `n` images, in argument order. `act` and
/// `has_bias` are zero when the epilogue runs as its own pass.
fn gemm_consts(geom: &ConvGeom, input: &Storage, output: &Storage, n: usize, act: u32, has_bias: bool) -> [u32; 11] {
    let (oh, ow) = geom.out_hw();
    let taps = geom.kh * geom.kw;
    let k = taps * geom.cin;
    [n * oh * ow, geom.cout, k, k.div_ceil(32) * 32, oh * ow, input.img(), output.img(), geom.cin, taps,
     act as usize, has_bias as usize]
        .map(|c| c as u32)
}

/// Dynamic shared bytes of a block: `stages` of an A and a B tile with padded rows.
fn gemm_shared(bm: u16, bn: u16, bk: u16, stages: u16) -> u32 {
    if bm == 256 {
        // the swizzled rows of `Tn` have no padding
        return stages as u32 * (bm as u32 + bn as u32) * bk as u32 * 2;
    }
    stages as u32 * (bm as u32 + bn as u32) * (bk as u32 + 8) * 2
}

/// The source and entry of `variant` with everything but the image count compiled in; the
/// launch takes the same arguments, grid and shared memory as the generic entry. Pure text:
/// no device is touched.
pub fn specialized_source(geom: &ConvGeom, input: &Storage, output: &Storage, variant: ConvVariant, act: u32,
                          has_bias: bool) -> (String, String) {
    shape_source(geom, input, output, variant, act, has_bias, false)
}

/// `specialized_source`, with the running sums of a tiled variant in f16 if `acc16`.
fn shape_source(geom: &ConvGeom, input: &Storage, output: &Storage, variant: ConvVariant, act: u32, has_bias: bool,
                acc16: bool) -> (String, String) {
    match variant {
        ConvVariant::DirectFused | ConvVariant::DirectSplit => {
            let fused = variant == ConvVariant::DirectFused && (has_bias || act != 0);
            let c = direct_consts(geom, input, output, 0, act, has_bias);
            let names = ["img", "row_step", "rowlen", "out_c", "opix", "c16", "npix", "nimg", "lg", "oimg", "cin",
                         "pstride", "act", "has_bias"];
            let fixed: Vec<(&str, u32)> = names.into_iter().zip(c).filter(|&(n, _)| n != "nimg").collect();
            let name = if fused { "cnn_conv_fused_f16" } else { "cnn_conv_f16" };
            (cnn::spec_source(cnn::SpecKind::Direct { fused }, &fixed), name.into())
        }
        ConvVariant::Gemm(_) | ConvVariant::GemmFused(_) | ConvVariant::Small { .. } | ConvVariant::Deep { .. }
        | ConvVariant::Narrow { .. } | ConvVariant::Tn { .. } => {
            let (_, bn, fused) = variant.tile().expect("a tiled variant");
            let (act, hb) = if fused { (act, has_bias) } else { (0, false) };
            let c = gemm_consts(geom, input, output, 0, act, hb);
            let names = ["M", "N", "K", "kpad", "opix", "iimg", "oimg", "cin", "ntaps", "act", "has_bias"];
            let fixed: Vec<(&str, u32)> = names.into_iter().zip(c).filter(|&(n, _)| n != "M").collect();
            tile_source(variant, bn, acc16 || matches!(variant, ConvVariant::Tn { .. }), &fixed)
        }
    }
}

/// A source of the one entry of a tiled variant, its `fixed` arguments compiled in.
fn tile_source(variant: ConvVariant, bn: u16, acc16: bool, fixed: &[(&str, u32)]) -> (String, String) {
    let (bm, ..) = variant.tile().expect("a tiled variant");
    let ((bk, stages), mw) = (variant.depth(), variant.warp_rows());
    (cnn::spec_source(cnn::SpecKind::Igemm { bm, bn, stages, bk, mw, acc16 }, fixed), cnn::igemm_entry(bm, bn, bk, stages, mw))
}

/// `OJAS_GEMM_ACC16=1`: the tiled variants keep their running sums in f16. The tensor cores
/// run that at twice the rate of f32 sums; the results are less precise, so it is off unless
/// asked for. The direct variants keep f32 sums either way.
fn acc16_asked() -> bool {
    std::env::var("OJAS_GEMM_ACC16").is_ok_and(|v| v == "1")
}

/// The one kernel of [`matmul_int8`], for every shape.
pub(crate) fn matmul_int8_source() -> String {
    format!("#define OJAS_Q8_MATMUL 1\n{}", crate::kernels::q8::source())
}

/// The kernel of [`matmul_half`] and its entry: with everything but the row count compiled in for
/// a `shape` (`n`, `k`, whether there is a bias), or the general one, which takes those too.
pub(crate) fn matmul_half_source(shape: Option<(usize, usize, bool)>, exact: bool) -> (String, String) {
    // a row is a pixel of an image of one
    let mut fixed = vec![("opix", 1), ("ntaps", 1), ("act", 0)];
    if let Some((n, k, bias)) = shape {
        let v = [n, k, k, 1, k, n, k, 1, 0, usize::from(bias)].map(|c| c as u32);
        fixed = ["N", "K", "kpad", "opix", "iimg", "oimg", "cin", "ntaps", "act", "has_bias"].into_iter().zip(v).collect();
    }
    let (source, entry) = tile_source(ConvVariant::Tn { fused: false }, 128, !exact, &fixed);
    (format!("#define OJAS_TN_MATMUL 1\n{source}"), entry)
}

/// The kernel of [`matmul_half_act16`] for a shape and an activation.
fn matmul_half_act16_source((n, k, bias): (usize, usize, bool), act: u32, exact: bool) -> (String, String) {
    let v = [n, k, k, 1, k, n, k, 1, act as usize, usize::from(bias)].map(|c| c as u32);
    let fixed: Vec<(&str, u32)> = ["N", "K", "kpad", "opix", "iimg", "oimg", "cin", "ntaps", "act", "has_bias"].into_iter().zip(v).collect();
    let (source, entry) = tile_source(ConvVariant::Tn { fused: false }, 128, !exact, &fixed);
    (format!("#define OJAS_TN_MATMUL 1\n#define OJAS_TN_OUT16 1\n{source}"), entry)
}

/// [`matmul_half`] with the result as f16 after the activation `act` (the conv kernels' numbering:
/// 14 is GELU with tanh), in a buffer of `m * n` halves: what a matrix that follows reads, without
/// the f32 result and the pass that activates and narrows it. `n` is a multiple of 8.
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_half_act16(g: &CudaGpu, x: &CuBuf, w: &CuBuf, y: &CuBuf, bias: Option<&CuBuf>, m: usize, n: usize, k: usize, act: u32) -> Result<()> {
    matmul_half_act16_summed(g, x, w, y, bias, m, n, k, act, exact_sums())
}

/// [`matmul_half_act16`], with f32 sums if `exact`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_half_act16_summed(g: &CudaGpu, x: &CuBuf, w: &CuBuf, y: &CuBuf, bias: Option<&CuBuf>, m: usize, n: usize, k: usize, act: u32, exact: bool) -> Result<()> {
    ensure!(k % 32 == 0 && n % 8 == 0, "a {k} x {n} matrix is not a multiple of 32 by 8");
    type Made = std::collections::HashMap<((usize, usize, bool), u32, bool), crate::CuPipeline>;
    let key = ((n, k, bias.is_some()), act, exact);
    static MADE: std::sync::Mutex<Option<Made>> = std::sync::Mutex::new(None);
    let f = {
        let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
        let made = made.get_or_insert_with(Default::default);
        if let std::collections::hash_map::Entry::Vacant(slot) = made.entry(key) {
            let (source, entry) = matmul_half_act16_source(key.0, act, exact);
            slot.insert(g.kept_pipeline(intern(source), &entry)?);
        }
        made[&key].clone()
    };
    launch_half(g, &f, x, w, y, bias, m, n, k)
}

/// The kernel for a shape. Where it is not at hand and cannot be compiled (`OJAS_NVRTC=0`, or no
/// toolkit), the general one, which gives the same bytes.
fn matmul_half_kernel(g: &CudaGpu, shape: (usize, usize, bool), exact: bool) -> Result<crate::CuPipeline> {
    let (source, entry) = matmul_half_source(Some(shape), exact);
    match g.kept_pipeline(intern(source), &entry) {
        Err(e) if crate::kernel_cache::is_missing(&e) => {
            let (general, entry) = matmul_half_source(None, exact);
            // the shape's own error says more than the general kernel's would
            g.kept_pipeline(intern(general), &entry).map_err(|_| e)
        }
        made => made,
    }
}

/// `y[m, n] = scale[m] * (x[m, k] · w[n, k]ᵀ) * wscale[n] + bias`, `x` and `w` int8, the
/// rest f32: the int8 convolution as a dense 1x1 over `m` pixels in a row, on the int8
/// tensor cores. `k` is a multiple of 64.
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_int8(g: &CudaGpu, x: &CuBuf, scale: &CuBuf, w: &CuBuf, wscale: &CuBuf, y: &CuBuf, bias: Option<&CuBuf>, m: usize, n: usize, k: usize) -> Result<()> {
    ensure!(k % 64 == 0, "a width of {k} is not a multiple of 64");
    static MADE: std::sync::Mutex<Option<crate::CuPipeline>> = std::sync::Mutex::new(None);
    let f = {
        let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
        if made.is_none() {
            *made = Some(g.kept_pipeline(intern(matmul_int8_source()), crate::kernels::q8::Q8_ENTRY)?);
        }
        made.clone().context("the int8 kernel")?
    };
    // M, N, K, kpad, opix, iimg, oimg, cin, ntaps, act, has_bias, outs (f16), inv_sy
    let consts = [m, n, k, k, 1, k, n, k, 1, 0, usize::from(bias.is_some()), 1, 0].map(|c| c as u32);
    // x, w, y, y8, xoff (here the row scales), yoff, toff, wsc, bias
    let bufs = [(x, 0), (w, 0), (y, 0), (y, 0), (scale, 0), (w, 0), (w, 0), (wscale, 0), (bias.unwrap_or(wscale), 0)];
    g.dispatch_pipeline(&f, &bufs, &consts, cnn::igemm_grid(m, n, 256, 128), [256, 1, 1], crate::kernels::q8::Q8_SHARED)
}

/// `OJAS_GEMM_EXACT=1`: [`matmul_half`] keeps f32 sums, at about three quarters of the speed.
pub(crate) fn exact_sums() -> bool {
    std::env::var("OJAS_GEMM_EXACT").is_ok_and(|v| v == "1")
}

/// `y[m, n] = x[m, k] · w[n, k]ᵀ + bias`, `x` and `w` half, `y` and `bias` f32, on the 256 x 128 tile with half sums: a 1x1
/// convolution over `m` pixels in a row is exactly this product, and that tile runs it at
/// the tensor cores' half-sum rate. `k` is a multiple of 32, `n` of 4 (the kernel writes four outputs at a time).
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_half(g: &CudaGpu, x: &CuBuf, w: &CuBuf, y: &CuBuf, bias: Option<&CuBuf>, m: usize, n: usize, k: usize) -> Result<()> {
    matmul_half_summed(g, x, w, y, bias, m, n, k, exact_sums())
}

/// [`matmul_half`], with f32 sums if `exact`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_half_summed(g: &CudaGpu, x: &CuBuf, w: &CuBuf, y: &CuBuf, bias: Option<&CuBuf>, m: usize, n: usize, k: usize, exact: bool) -> Result<()> {
    ensure!(k % 32 == 0, "a width of {k} is not a multiple of 32");
    ensure!(n % 4 == 0, "{n} outputs are not a multiple of 4");
    type Made = std::collections::HashMap<((usize, usize, bool), bool), crate::CuPipeline>;
    let key = ((n, k, bias.is_some()), exact);
    static MADE: std::sync::Mutex<Option<Made>> = std::sync::Mutex::new(None);
    let f = {
        let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
        let made = made.get_or_insert_with(Default::default);
        if let std::collections::hash_map::Entry::Vacant(slot) = made.entry(key) {
            slot.insert(matmul_half_kernel(g, key.0, exact)?);
        }
        made[&key].clone()
    };
    launch_half(g, &f, x, w, y, bias, m, n, k)
}

/// How many parts of `k` a `m` x `n` product is split into so that its blocks fill the card's waves: the 256 x 128 tile
/// of a product with few rows (a text stream's 256) leaves most multiprocessors idle. 1 when splitting does not pay.
pub(crate) fn split_parts(m: usize, n: usize, k: usize) -> usize {
    const SMS: usize = 84;
    let tiles = m.div_ceil(256) * n.div_ceil(128);
    let cost = |s: usize| (tiles * s).div_ceil(SMS) as f64 / s as f64;
    let steps = k / 32;
    let best = [2usize, 3, 4, 6, 8].into_iter().filter(|s| steps % s == 0).min_by(|a, b| cost(*a).total_cmp(&cost(*b)));
    match best {
        Some(s) if k % 32 == 0 && cost(s) < 0.8 * cost(1) => s,
        _ => 1,
    }
}

/// [`matmul_half_summed`] (f32 sums, an f32 result) with `k` cut into `parts` runs, one z of the grid each over its
/// own columns of `x` and `w`: the partial results land one after the other in `out` (`parts` times `m * n` f32, the
/// bias in the first), for the caller to add (`qi_add_parts`). More blocks for a product of few rows.
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_half_split(g: &CudaGpu, x: &CuBuf, w: &CuBuf, out: &CuBuf, bias: Option<&CuBuf>, m: usize, n: usize, k: usize, parts: usize) -> Result<()> {
    ensure!(k % (32 * parts) == 0 && n % 4 == 0, "{k} deep, {n} wide cannot be cut in {parts}");
    type Made = std::collections::HashMap<(usize, usize, usize, bool), crate::CuPipeline>;
    static MADE: std::sync::Mutex<Option<Made>> = std::sync::Mutex::new(None);
    let part = k / parts;
    let key = (n, k, parts, bias.is_some());
    let f = {
        let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
        let made = made.get_or_insert_with(Default::default);
        if let std::collections::hash_map::Entry::Vacant(slot) = made.entry(key) {
            let v = [n, part, k, 1, k, n, k, 1, 0, usize::from(bias.is_some())].map(|c| c as u32);
            let fixed: Vec<(&str, u32)> = ["N", "K", "kpad", "opix", "iimg", "oimg", "cin", "ntaps", "act", "has_bias"].into_iter().zip(v).collect();
            let (source, entry) = tile_source(ConvVariant::Tn { fused: false }, 128, false, &fixed);
            slot.insert(g.kept_pipeline(intern(format!("#define OJAS_TN_MATMUL 1\n#define OJAS_TN_SPLITK 1\n{source}")), &entry)?);
        }
        made[&key].clone()
    };
    let consts = [m, n, part, k, 1, k, n, k, 1, 0, usize::from(bias.is_some())].map(|c| c as u32);
    let [a, b, _] = cnn::igemm_grid(m, n, 256, 128);
    let b_ = bias.unwrap_or(w);
    g.dispatch_pipeline(&f, &[(x, 0), (w, 0), (out, 0), (w, 0), (w, 0), (w, 0), (b_, 0)], &consts, [a, b, parts as u32], [256, 1, 1], gemm_shared(256, 128, 32, 3))
}

#[allow(clippy::too_many_arguments)]
fn launch_half(g: &CudaGpu, f: &crate::CuPipeline, x: &CuBuf, w: &CuBuf, y: &CuBuf, bias: Option<&CuBuf>, m: usize, n: usize, k: usize) -> Result<()> {
    let consts = [m, n, k, k, 1, k, n, k, 1, 0, usize::from(bias.is_some())].map(|c| c as u32);
    let bufs = [(x, 0), (w, 0), (y, 0), (w, 0), (w, 0), (w, 0), (bias.unwrap_or(w), 0)];
    // no `submit`: that waits for the stream, and the caller has more to queue behind this
    g.dispatch_pipeline(f, &bufs, &consts, cnn::igemm_grid(m, n, 256, 128), [256, 1, 1], gemm_shared(256, 128, 32, 3))
}

/// One copy of each distinct source, kept for the process: modules are cached by source.
fn intern(source: String) -> &'static str {
    static SEEN: std::sync::Mutex<Option<std::collections::HashSet<&'static str>>> = std::sync::Mutex::new(None);
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let seen = seen.get_or_insert_with(Default::default);
    if let Some(&s) = seen.get(source.as_str()) {
        return s;
    }
    let s: &'static str = Box::leak(source.into_boxed_str());
    seen.insert(s);
    s
}

/// The tiled implicit-GEMM form of the conv (`cnn_igemm_f16`).
struct GemmPart {
    w: CuBuf,
    xoff: CuBuf,
    yoff: CuBuf,
    toff: CuBuf,
    kpad: usize,
}

/// How a planned conv runs. All variants compute the same convolution (the conv
/// output is rounded to f16 before the bias in every one), but they accumulate in
/// fp32 in different orders, so a few outputs can round differently between them.
/// Speed differs per layer, so executors autotune (`ConvPlan::variants`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ConvVariant {
    /// direct kernel with the bias/activation epilogue fused in
    DirectFused,
    /// direct kernel, then the cnn_bias_act_nhwc pass
    DirectSplit,
    /// tiled implicit GEMM with an N tile of 128 / 64 / 32 output channels,
    /// then the cnn_bias_act_nhwc pass
    Gemm(u16),
    /// tiled implicit GEMM with the bias/activation epilogue fused in
    GemmFused(u16),
    /// either of those with an M tile of 64 or 32 output pixels in place of 128: more,
    /// smaller blocks for a layer with few pixels. Same bytes as the 128-row tile.
    Small { m: u16, n: u16, fused: bool },
    /// an `m` x 32 tile with more load stages, or a K step of 64, or both: which pays
    /// depends on the layer. Same bytes as the other tiles 32 channels wide.
    Deep { m: u16, k: u16, stages: u16, fused: bool },
    /// an `m` (32 or 16) x 32 tile with a warp to every 16 rows in place of 32: twice the
    /// warps in flight for a layer with too few tiles to fill the card. Same bytes again.
    Narrow { m: u16, k: u16, stages: u16, fused: bool },
    /// the 256 x 128 x 32 block of 8 warps of 64 x 64 with 3 stages and swizzled shared rows,
    /// sums in f16 (`cnn_igemm_tn_body`; on by default, `OJAS_GEMM_TN=0` turns it off)
    Tn { fused: bool },
}

/// `(M tile, K step, load stages)` of the `Narrow` variants.
const NARROW: [(u16, u16, u16); 6] = [(32, 32, 2), (32, 32, 3), (32, 64, 2), (16, 32, 2), (16, 32, 3), (16, 64, 2)];

/// `(M tile, K step, load stages)` of the `Deep` variants.
const DEEP: [(u16, u16, u16); 9] = [(128, 32, 3), (128, 64, 2), (128, 64, 4), (64, 32, 3), (64, 64, 2), (64, 64, 5),
    (32, 32, 3), (32, 64, 2), (32, 64, 5)];

impl ConvVariant {
    /// `(M tile, N tile, epilogue fused)` of a tiled implicit-GEMM variant.
    pub fn tile(self) -> Option<(u16, u16, bool)> {
        match self {
            ConvVariant::Gemm(n) => Some((128, n, false)),
            ConvVariant::GemmFused(n) => Some((128, n, true)),
            ConvVariant::Small { m, n, fused } => Some((m, n, fused)),
            ConvVariant::Deep { m, fused, .. } | ConvVariant::Narrow { m, fused, .. } => Some((m, 32, fused)),
            ConvVariant::Tn { fused } => Some((256, 128, fused)),
            ConvVariant::DirectFused | ConvVariant::DirectSplit => None,
        }
    }

    /// `(K step, load stages)` of a tiled variant.
    fn depth(self) -> (u16, u16) {
        match self {
            ConvVariant::Deep { k, stages, .. } | ConvVariant::Narrow { k, stages, .. } => (k, stages),
            ConvVariant::Tn { .. } => (32, 3),
            _ => (32, 2),
        }
    }

    /// m16 rows of the tile that a warp of a tiled variant covers.
    fn warp_rows(self) -> u16 {
        match self {
            ConvVariant::Narrow { .. } => 1,
            ConvVariant::Tn { .. } => 4,
            _ => 2,
        }
    }
}

/// A convolution ready to dispatch: uploaded weights/bias/tables + launch data.
pub struct ConvPlan {
    pub geom: ConvGeom,
    /// Standalone-compiled kernel (experiments): used instead of the family entry.
    pub func: Option<crate::CuPipeline>,
    /// A kernel with this plan's geometry compiled in, and the variant it was made for
    /// (`specialize`).
    spec: Option<(ConvVariant, crate::CuPipeline)>,
    wpk: CuBuf,
    bias: CuBuf,
    tpo: CuBuf,
    tpy: CuBuf,
    has_bias: bool,
    act: u32,
    gemm: Option<GemmPart>,
    /// selected variant (default: GEMM when planned, else fused direct)
    pub variant: ConvVariant,
    pub input: Storage,
    pub output: Storage,
    lg: usize,
    tpi: usize,
    /// tiled variants sum in f16 (`OJAS_GEMM_ACC16`)
    acc16: bool,
    /// the `Tn` variants with this conv's geometry compiled in, made on first use: the generic form
    /// is a fifth slower, so the tuner and the run both use the compiled-in one
    tn_spec: std::sync::Mutex<std::collections::HashMap<ConvVariant, crate::CuPipeline>>,
    /// the conv on int8 (`enable_q8`), which then runs in place of every variant
    q8: Option<Q8Plan>,
}

/// What a plan needs to run as an int8 conv: the kernel plan, the int8 copy of its input image (a
/// shadow of the f16 buffer: same layout, one byte a value) and, when a conv that feeds this one
/// writes the copy, `quantise_input` is off; else this plan makes the copy itself before it runs.
struct Q8Plan {
    conv: Q8Conv,
    x8: Option<std::sync::Arc<CuBuf>>,
    /// where the channels read start in the image, in values (the f16 buffer's own offset in its
    /// arena is not the copy's)
    x_at: u64,
    quantise_input: bool,
    y8: Option<(std::sync::Arc<CuBuf>, f32)>,
    y_at: u64,
    /// the f16 output is not written: only int8 convs read it
    skip_f16: bool,
    quant: std::sync::Mutex<Option<crate::CuPipeline>>,
}

impl ConvPlan {
    /// `act`: 0 none, 1 SiLU, 2 sigmoid (the cnn_bias_act codes).
    /// `out_pad`: zero border of the output image (for the next conv).
    /// Input storage is exactly the padding the conv needs.
    pub fn new(g: &CudaGpu, geom: ConvGeom, w: &[f32], bias: Option<&[f32]>, act: u32, out_pad: usize) -> Result<Self> {
        let input = Storage { c: geom.cin, cs: geom.cin, h: geom.h, w: geom.w, pad: geom.max_pad(), spare: geom.spare_cols() };
        let (oh, ow) = geom.out_hw();
        let output = Storage { c: geom.cout, cs: geom.cout, h: oh, w: ow, pad: out_pad, spare: 0 };
        Self::with_storage(g, geom, w, bias, act, input, output)
    }

    /// General form: read from / write to images with their own padding.
    /// Requires `input.pad` >= every conv pad and enough right-hand columns for the
    /// phantom kernel columns; `input.c == geom.cin`, `output.c == geom.cout`.
    pub fn with_storage(g: &CudaGpu, geom: ConvGeom, w: &[f32], bias: Option<&[f32]>, act: u32, input: Storage, output: Storage) -> Result<Self> {
        if geom.kw_eff().is_none() {
            bail!("conv {geom:?}: kw*cin cannot reach a multiple of 16; widen channel storage");
        }
        ensure!(input.c == geom.cin && input.h == geom.h && input.w == geom.w, "input storage {input:?} vs {geom:?}");
        ensure!(input.cs == input.c || geom.cin % 16 == 0, "conv reading a channel slice needs cin % 16 == 0");
        let [pt, pl, _, pr] = geom.pads;
        ensure!(input.pad >= geom.max_pad(), "input storage pad {} < conv pads {:?}", input.pad, geom.pads);
        // last phantom column read: (ow-1)*sw + (pad_in - pl) + kwe - 1 < wp
        ensure!(input.pad + input.spare >= pr + geom.spare_cols(),
                "input storage lacks {} spare columns", geom.spare_cols());
        let (oh, ow) = geom.out_hw();
        ensure!(output.c == geom.cout && output.h == oh && output.w == ow, "output storage {output:?} vs {geom:?}");
        let wpk = pack_weights(&geom, w)?;
        let (offy, offx) = (input.pad - pt, input.pad - pl);
        let (opix, tpi) = (oh * ow, (oh * ow).div_ceil(NPIX));
        let (mut tpo, mut tpy) = (vec![0u32; tpi * 64], vec![0u32; tpi * 64]);
        for p in 0..opix {
            let (oy, ox) = (p / ow, p % ow);
            tpo[p] = (((oy * geom.sh + offy) * input.wp() + ox * geom.sw + offx) * input.cs) as u32;
            tpy[p] = (((oy + output.pad) * output.wp() + ox + output.pad) * output.cs) as u32;
        }
        let bits = |v: &[u32]| v.iter().map(|&u| f32::from_bits(u)).collect::<Vec<_>>();
        let lg = group_bits(geom.cout);
        // implicit GEMM (chosen at dispatch when the buffer offsets allow
        // 16-byte copies): whole taps of cin % 8 channels
        let taps = geom.kh * geom.kw;
        let gemm_ok = geom.cin % 8 == 0 && input.cs % 8 == 0 && output.cs % 2 == 0 && taps <= 64
            && std::env::var("OJAS_GEMM").map_or(true, |v| v != "0");
        let gemm = if gemm_ok {
            let (cin, cout) = (geom.cin, geom.cout);
            let k = taps * cin;
            let (kpad, npad) = (k.div_ceil(32) * 32, cout.div_ceil(128) * 128);
            let mut wm = vec![0.0f32; npad * kpad];
            for oc in 0..cout {
                for ic in 0..cin {
                    for t in 0..taps {
                        wm[oc * kpad + t * cin + ic] = w[(oc * cin + ic) * taps + t];
                    }
                }
            }
            let (mut xo, mut yo) = (vec![0u32; opix], vec![0u32; opix]);
            for p in 0..opix {
                xo[p] = tpo[p];
                yo[p] = tpy[p];
            }
            let to: Vec<u32> = (0..taps)
                .map(|t| (((t / geom.kw) * input.wp() + t % geom.kw) * input.cs) as u32)
                .collect();
            Some(GemmPart { w: g.upload_f16(&wm), xoff: g.upload(&bits(&xo)), yoff: g.upload(&bits(&yo)),
                            toff: g.upload(&bits(&to)), kpad })
        } else {
            None
        };
        // default before autotuning: the GEMM on wide 1x1 layers (measured)
        let gemm_default = gemm.is_some() && taps == 1 && geom.sh == 1 && geom.sw == 1
            && geom.cin >= 64 && geom.cout >= 64;
        Ok(ConvPlan {
            geom,
            func: None,
            spec: None,
            wpk: g.upload(&bits(&wpk)),
            bias: g.upload_f16(bias.unwrap_or(&[0.0])),
            tpo: g.upload(&bits(&tpo)),
            tpy: g.upload(&bits(&tpy)),
            has_bias: bias.is_some(),
            act,
            variant: if gemm_default { ConvVariant::Gemm(128) } else { ConvVariant::DirectFused },
            gemm,
            input,
            output,
            lg,
            tpi,
            acc16: acc16_asked(),
            tn_spec: Default::default(),
            q8: None,
        })
    }

    /// Run this conv on int8 values (see `Q8Conv`), its input quantised by `input_scale`. `w` and `bias`
    /// as given to `with_storage`. False (and nothing changes) when the int8 kernel cannot take this
    /// conv. The input copy comes from `q8_input`, the output copy (for a following int8 conv) from
    /// `q8_output`.
    pub fn enable_q8(&mut self, g: &CudaGpu, w: &[f32], bias: Option<&[f32]>, input_scale: f32) -> Result<bool> {
        if !Q8Conv::fits(&self.geom, &self.input, &self.output) || !(input_scale > 0.0 && input_scale.is_finite()) {
            return Ok(false);
        }
        let conv = Q8Conv::new(g, self.geom, w, bias, self.act, self.input, self.output, input_scale)?;
        self.q8 = Some(Q8Plan { conv, x8: None, x_at: 0, quantise_input: true, y8: None, y_at: 0, skip_f16: false, quant: Default::default() });
        Ok(true)
    }

    /// The int8 copy of the input image; `quantise`: this conv makes it from the f16 input each run.
    pub fn q8_input(&mut self, shadow: std::sync::Arc<CuBuf>, quantise: bool, at: u64) {
        if let Some(q) = &mut self.q8 {
            q.x_at = at;
            q.x8 = Some(shadow);
            q.quantise_input = quantise;
        }
    }

    /// Also write the output as int8 values `round(v / scale)` into `shadow`, which has the output
    /// buffer's layout.
    pub fn q8_output(&mut self, shadow: std::sync::Arc<CuBuf>, scale: f32, at: u64) {
        if let Some(q) = &mut self.q8 {
            q.y_at = at;
            q.y8 = Some((shadow, scale));
        }
    }

    /// Leave the f16 output unwritten (when every reader of it is an int8 conv fed through `q8_output`).
    pub fn q8_skip_f16(&mut self) {
        if let Some(q) = &mut self.q8 {
            if q.y8.is_some() {
                q.skip_f16 = true;
            }
        }
    }

    pub fn q8_on(&self) -> bool {
        self.q8.is_some()
    }

    fn dispatch_q8(&self, g: &CudaGpu, q: &Q8Plan, x: (&CuBuf, u64), y: (&CuBuf, u64), n: usize) -> Result<()> {
        let x8 = q.x8.as_ref().ok_or_else(|| anyhow::anyhow!("int8 conv without its input copy"))?;
        // OJAS_INT8_NOQUANT: leave the quantise pass out (timing only: the result is wrong) to see what an
        // input made for free would save
        if q.quantise_input && std::env::var_os("OJAS_INT8_NOQUANT").is_none() {
            let st = &self.input;
            let count = n * st.hp() * st.wp() * st.c;
            // 8 values a thread when the rows and offsets allow 16-byte reads
            let wide = st.c % 8 == 0 && st.cs % 8 == 0 && x.1 % 16 == 0 && q.x_at % 8 == 0;
            let f = {
                let mut p = q.quant.lock().unwrap_or_else(|e| e.into_inner());
                if p.is_none() {
                    let entry = if wide { crate::kernels::q8::QUANT8_ENTRY } else { crate::kernels::q8::QUANT_ENTRY };
                    *p = Some(g.kept_pipeline(intern(crate::kernels::q8::source()), entry)?);
                }
                p.clone().unwrap()
            };
            let consts = [count as u32, st.c as u32, st.cs as u32, (1.0 / q.conv.input_scale).to_bits()];
            let threads = if wide { count / 8 } else { count };
            g.dispatch_pipeline(&f, &[(x.0, x.1), (x8, q.x_at)], &consts, [threads.div_ceil(256).min(8192) as u32, 1, 1], [256, 1, 1], 0)?;
        }
        let y8 = q.y8.as_ref().map(|(b, s)| (&**b, q.y_at, *s));
        q.conv.dispatch(g, (x8, q.x_at), (!q.skip_f16 || y8.is_none()).then_some(y), y8, n)
    }

    /// Device bytes held by this plan (weights in every packed form, tables).
    pub fn device_bytes(&self) -> usize {
        let mut n = [&self.wpk, &self.bias, &self.tpo, &self.tpy].iter().map(|b| b.len()).sum::<usize>();
        if let Some(q) = &self.q8 {
            n += q.conv.tables().iter().map(|b| b.len()).sum::<usize>();
        }
        if let Some(gp) = &self.gemm {
            n += [&gp.w, &gp.xoff, &gp.yoff, &gp.toff].iter().map(|b| b.len()).sum::<usize>();
        }
        n
    }

    /// The plan's own buffers, which its launches only read.
    pub fn tables(&self) -> Vec<&CuBuf> {
        let mut v = vec![&self.wpk, &self.bias, &self.tpo, &self.tpy];
        if let Some(q) = &self.q8 {
            v.extend(q.conv.tables());
        }
        if let Some(gp) = &self.gemm {
            v.extend([&gp.w, &gp.xoff, &gp.yoff, &gp.toff]);
        }
        v
    }

    /// Variants this plan can run (for autotuning).
    pub fn variants(&self) -> Vec<ConvVariant> {
        if self.q8.is_some() {
            return vec![self.variant];
        }
        let mut v = vec![ConvVariant::DirectFused, ConvVariant::DirectSplit];
        if self.gemm.is_some() {
            let epi = self.has_bias || self.act != 0;
            for bn in [128u16, 64, 32] {
                v.push(ConvVariant::Gemm(bn));
                if epi {
                    v.push(ConvVariant::GemmFused(bn));
                }
            }
            if std::env::var("OJAS_GEMM_SMALL").map_or(true, |s| s != "0") {
                for m in [64u16, 32] {
                    for n in [64u16, 32] {
                        v.push(ConvVariant::Small { m, n, fused: false });
                        if epi {
                            v.push(ConvVariant::Small { m, n, fused: true });
                        }
                    }
                }
            }
            if std::env::var("OJAS_GEMM_NARROW").map_or(true, |s| s != "0") {
                for (m, k, stages) in NARROW {
                    v.push(ConvVariant::Narrow { m, k, stages, fused: false });
                    if epi {
                        v.push(ConvVariant::Narrow { m, k, stages, fused: true });
                    }
                }
            }
            let (oh, ow) = self.geom.out_hw();
            let tn_fits = self.geom.cout >= 128 && self.geom.cout % 8 == 0 && self.geom.kh * self.geom.kw * self.geom.cin >= 128 && oh * ow >= 400;
            if tn_fits && std::env::var("OJAS_GEMM_TN").map_or(true, |s| s != "0") {
                v.push(ConvVariant::Tn { fused: false });
                if epi {
                    v.push(ConvVariant::Tn { fused: true });
                }
            }
            if std::env::var("OJAS_GEMM_DEEP").map_or(true, |s| s != "0") {
                for (m, k, stages) in DEEP {
                    v.push(ConvVariant::Deep { m, k, stages, fused: false });
                    if epi {
                        v.push(ConvVariant::Deep { m, k, stages, fused: true });
                    }
                }
            }
        }
        v
    }

    /// The variant a dispatch at these byte offsets runs when `v` is selected: the GEMM
    /// kernels need aligned offsets and fall back to the direct ones.
    pub fn runs_as(&self, v: ConvVariant, x_off: u64, y_off: u64) -> ConvVariant {
        match v {
            ConvVariant::DirectFused | ConvVariant::DirectSplit => v,
            _ if self.gemm.is_some() && x_off % 16 == 0 && y_off % 4 == 0 && self.func.is_none() => v,
            _ if v.tile().is_some_and(|t| t.2) => ConvVariant::DirectFused,
            _ => ConvVariant::DirectSplit,
        }
    }

    /// Compile and use a kernel with this plan's geometry built in for the selected variant
    /// (`on`), or go back to the generic one. The arithmetic and its order are the generic
    /// kernel's. Choose the variant first; another variant runs generic. Compiled kernels are
    /// kept on disk between processes (`kernel_cache`; `OJAS_KERNEL_CACHE=0` turns that off).
    pub fn specialize(&mut self, g: &CudaGpu, on: bool) -> Result<()> {
        self.spec = None;
        if on && self.q8.is_none() {
            let (source, entry) = shape_source(&self.geom, &self.input, &self.output, self.variant, self.act, self.has_bias, self.acc16);
            // kept on disk: a model has dozens of these, and each takes NVRTC a moment
            let pipeline = g.kept_pipeline(intern(source), &entry)?;
            self.spec = Some((self.variant, pipeline));
        }
        Ok(())
    }

    /// Output image size (rows, cols) including its padding.
    pub fn out_padded_hw(&self) -> (usize, usize) {
        (self.output.hp(), self.output.wp())
    }

    /// Enqueue on `enc` for `n` images. `x`: padded NHWC input (see module
    /// docs); `y`: NHWC output of `out_padded_hw()` × cout per image.
    pub fn dispatch(&self, g: &CudaGpu, enc: &<CudaGpu as ojas_core::Device>::Enc, x: &CuBuf, y: &CuBuf, n: usize) -> Result<()> {
        self.dispatch_at(g, enc, (x, 0), (y, 0), n)
    }

    /// `dispatch` with byte offsets into the input/output buffers (channel
    /// slices: offset = first channel × 2 bytes).
    pub fn dispatch_at(&self, g: &CudaGpu, enc: &<CudaGpu as ojas_core::Device>::Enc, x: (&CuBuf, u64), y: (&CuBuf, u64), n: usize) -> Result<()> {
        if let Some(q) = &self.q8 {
            return self.dispatch_q8(g, q, x, y, n);
        }
        let geom = &self.geom;
        let (oh, ow) = geom.out_hw();
        let (ng, tpb) = (1usize << self.lg, 8usize >> self.lg);
        let grid = [(n * self.tpi).div_ceil(tpb) as u32, geom.cout.div_ceil(16).div_ceil(ng) as u32, 1];
        let variant = self.runs_as(self.variant, x.1, y.1);
        let spec = self.spec.as_ref().filter(|(v, _)| *v == variant && self.func.is_none()).map(|(_, f)| f);
        match (&self.gemm, variant.tile()) {
            (Some(gp), Some((bm, bn, fused))) => {
                let m = n * oh * ow;
                let ((bk, stages), mw) = (variant.depth(), variant.warp_rows());
                let name = cnn::igemm_entry(bm, bn, bk, stages, mw);
                let smem = gemm_shared(bm, bn, bk, stages);
                let block = [cnn::igemm_threads(bm, mw) as u32, 1, 1];
                let (act, hb) = if fused { (self.act as usize, self.has_bias as usize) } else { (0, 0) };
                let gc = gemm_consts(geom, &self.input, &self.output, n, act as u32, hb != 0);
                debug_assert_eq!(gc[3] as usize, gp.kpad);
                let _ = enc;
                let bufs = [x, (&gp.w, 0), y, (&gp.xoff, 0), (&gp.yoff, 0), (&gp.toff, 0), (&self.bias, 0)];
                let grid = cnn::igemm_grid(m, geom.cout, bm, bn);
                let tn = if matches!(variant, ConvVariant::Tn { .. }) {
                    let mut map = self.tn_spec.lock().unwrap_or_else(|e| e.into_inner());
                    if !map.contains_key(&variant) {
                        let (source, entry) = shape_source(geom, &self.input, &self.output, variant, self.act, self.has_bias, true);
                        map.insert(variant, g.kept_pipeline(intern(source), &entry)?);
                    }
                    map.get(&variant).cloned()
                } else {
                    None
                };
                match spec.or(tn.as_ref()) {
                    Some(f) => g.dispatch_pipeline(f, &bufs, &gc, grid, block, smem)?,
                    // the family has the f32-sum entries only: the f16 ones are compiled
                    // on first use, one for every shape
                    None if self.acc16 || matches!(variant, ConvVariant::Tn { .. }) => {
                        // one compile for every shape, and one source built for the process:
                        // building and hashing it for each launch cost more than the kernel
                        static GENERIC16: std::sync::Mutex<Option<std::collections::HashMap<String, crate::CuPipeline>>> = std::sync::Mutex::new(None);
                        let cached = GENERIC16.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&name).cloned());
                        let f = match cached {
                            Some(f) => f,
                            None => {
                                let (source, entry) = tile_source(variant, bn, true, &[]);
                                let f = g.kept_pipeline(intern(source), &entry)?;
                                GENERIC16.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(name.clone(), f.clone());
                                f
                            }
                        };
                        g.dispatch_pipeline(&f, &bufs, &gc, grid, block, smem)?
                    }
                    None => g.dispatch_dyn_shared(&name, &bufs, &gc, grid, block, smem)?,
                }
                if fused {
                    return Ok(());
                }
            }
            _ => {
                let epi = self.has_bias || self.act != 0;
                let fused = variant == ConvVariant::DirectFused && epi;
                let c2 = direct_consts(geom, &self.input, &self.output, n, self.act, self.has_bias);
                let bufs = [x, (&self.wpk, 0), y, (&self.tpo, 0), (&self.tpy, 0), (&self.bias, 0)];
                let name = if fused { "cnn_conv_fused_f16" } else { "cnn_conv_f16" };
                match self.func.as_ref().or(spec) {
                    Some(f) => g.dispatch_pipeline(f, &bufs, &c2, grid, [256, 1, 1], 0)?,
                    None => g.dispatch(enc, name, &bufs, &c2, grid, [256, 1, 1])?,
                }
                let fused = fused || !epi;
                if fused {
                    return Ok(());
                }
            }
        }
        if self.has_bias || self.act != 0 {
            let o = &self.output;
            let total = n * oh * ow * geom.cout;
            let ep = [total, oh, ow, o.pad, o.wp(), geom.cout, o.img(), self.act as usize, self.has_bias as usize, o.cs]
                .map(|c| c as u32);
            g.dispatch(enc, "cnn_bias_act_nhwc_f16", &[y, (&self.bias, 0)], &ep,
                       [(total as u32).div_ceil(256), 1, 1], [256, 1, 1])?;
        }
        Ok(())
    }
}

/// A convolution on 8-bit integers (`kernels::q8`): the weights quantised per output channel
/// (`scale = max|w| / 127`), the input an int8 image of the plan's input storage made with
/// `input_scale` (`q = round(x / input_scale)`), the sums scaled back per channel in the epilogue.
/// It writes f16 and/or int8 (`output_scale`) images of the output storage.
pub struct Q8Conv {
    pub geom: ConvGeom,
    pub input: Storage,
    pub output: Storage,
    w8: CuBuf,
    wsc: CuBuf,
    bias: CuBuf,
    xoff: CuBuf,
    yoff: CuBuf,
    toff: CuBuf,
    dummy: CuBuf,
    kpad: usize,
    act: u32,
    has_bias: bool,
    pub input_scale: f32,
    pipe: std::sync::Mutex<Option<crate::CuPipeline>>,
}

/// The conv's weights `[cout, cin, kh, kw]` as int8 rows `[cout][kpad]` in tap-major order (the layout
/// of the implicit GEMM), and the scale of each output channel.
pub fn quantize_weights(geom: &ConvGeom, w: &[f32], kpad: usize) -> (Vec<u8>, Vec<f32>) {
    let (cin, cout, taps) = (geom.cin, geom.cout, geom.kh * geom.kw);
    let mut q = vec![0u8; cout * kpad];
    let mut sc = vec![0f32; cout];
    for oc in 0..cout {
        let mut mx = 0f32;
        for i in 0..cin * taps {
            mx = mx.max(w[oc * cin * taps + i].abs());
        }
        let s = if mx > 0.0 { mx / 127.0 } else { 1.0 };
        sc[oc] = s;
        for ic in 0..cin {
            for t in 0..taps {
                let v = (w[(oc * cin + ic) * taps + t] / s).round().clamp(-127.0, 127.0) as i8;
                q[oc * kpad + t * cin + ic] = v as u8;
            }
        }
    }
    (q, sc)
}

impl Q8Conv {
    /// Whether the kernel can run this conv: whole 16-byte chunks per tap, at least one block of columns.
    pub fn fits(geom: &ConvGeom, input: &Storage, output: &Storage) -> bool {
        geom.cin % 16 == 0 && input.cs % 16 == 0 && output.cs % 8 == 0 && geom.kh * geom.kw <= 64 && geom.cout % 8 == 0
    }

    pub fn new(g: &CudaGpu, geom: ConvGeom, w: &[f32], bias: Option<&[f32]>, act: u32, input: Storage, output: Storage, input_scale: f32) -> Result<Self> {
        ensure!(Self::fits(&geom, &input, &output), "conv {geom:?} does not fit the int8 kernel");
        ensure!(w.len() == geom.cout * geom.cin * geom.kh * geom.kw, "weight length");
        ensure!(input.c == geom.cin && input.h == geom.h && input.w == geom.w, "input storage {input:?} vs {geom:?}");
        let [pt, pl, _, pr] = geom.pads;
        ensure!(input.pad >= geom.max_pad() && input.pad + input.spare >= pr + geom.spare_cols(), "input storage too small for {geom:?}");
        let (oh, ow) = geom.out_hw();
        ensure!(output.c == geom.cout && output.h == oh && output.w == ow, "output storage {output:?} vs {geom:?}");
        let (cin, cout, taps) = (geom.cin, geom.cout, geom.kh * geom.kw);
        let kpad = (taps * cin).div_ceil(64) * 64;
        let (q, sw) = quantize_weights(&geom, w, kpad);
        let wsc: Vec<f32> = sw.iter().map(|s| s * input_scale).collect();
        let (offy, offx) = (input.pad - pt, input.pad - pl);
        let opix = oh * ow;
        let (mut xo, mut yo) = (vec![0f32; opix], vec![0f32; opix]);
        for p in 0..opix {
            let (oy, ox) = (p / ow, p % ow);
            xo[p] = f32::from_bits((((oy * geom.sh + offy) * input.wp() + ox * geom.sw + offx) * input.cs) as u32);
            yo[p] = f32::from_bits((((oy + output.pad) * output.wp() + ox + output.pad) * output.cs) as u32);
        }
        let to: Vec<f32> = (0..taps).map(|t| f32::from_bits((((t / geom.kw) * input.wp() + t % geom.kw) * input.cs) as u32)).collect();
        // the activation FLOOR keeps its floors after the bias
        let mut b = bias.map(|b| b.to_vec()).unwrap_or_else(|| vec![0.0]);
        b.resize(b.len().max(cout), 0.0);
        Ok(Q8Conv {
            geom, input, output,
            w8: g.upload_bytes(&q)?,
            wsc: g.upload(&wsc),
            bias: g.upload(&b),
            xoff: g.upload(&xo), yoff: g.upload(&yo), toff: g.upload(&to),
            dummy: g.upload(&[0.0; 4]),
            kpad, act, has_bias: bias.is_some(), input_scale,
            pipe: Default::default(),
        })
    }

    /// The plan's own buffers, which its launches only read.
    pub fn tables(&self) -> Vec<&CuBuf> {
        vec![&self.w8, &self.wsc, &self.bias, &self.xoff, &self.yoff, &self.toff]
    }

    /// Enqueue for `n` images. `x`: the int8 input image; `y`: the f16 output image, `y8`: the int8
    /// output image with the scale it is quantised by (`q = round(v / scale)`); either may be absent.
    pub fn dispatch(&self, g: &CudaGpu, x: (&CuBuf, u64), y: Option<(&CuBuf, u64)>, y8: Option<(&CuBuf, u64, f32)>, n: usize) -> Result<()> {
        ensure!(y.is_some() || y8.is_some(), "a conv with no output");
        let f = {
            let mut p = self.pipe.lock().unwrap_or_else(|e| e.into_inner());
            if p.is_none() {
                *p = Some(g.kept_pipeline(intern(crate::kernels::q8::source()), crate::kernels::q8::Q8_ENTRY)?);
            }
            p.clone().unwrap()
        };
        let geom = &self.geom;
        let (oh, ow) = geom.out_hw();
        let m = n * oh * ow;
        let taps = geom.kh * geom.kw;
        let inv = y8.map_or(0.0, |(_, _, s)| 1.0 / s);
        let outs = y.is_some() as u32 | (y8.is_some() as u32) << 1;
        let consts = [m, geom.cout, taps * geom.cin, self.kpad, oh * ow, self.input.img(), self.output.img(), geom.cin, taps,
                      self.act as usize, self.has_bias as usize].map(|c| c as u32);
        let consts = [consts.as_slice(), &[outs, inv.to_bits()]].concat();
        let dm = (&self.dummy, 0);
        let bufs = [x, (&self.w8, 0), y.unwrap_or(dm), y8.map_or(dm, |(b, o, _)| (b, o)),
                    (&self.xoff, 0), (&self.yoff, 0), (&self.toff, 0), (&self.wsc, 0), (&self.bias, 0)];
        let grid = cnn::igemm_grid(m, geom.cout, 256, 128);
        g.dispatch_pipeline(&f, &bufs, &consts, grid, [256, 1, 1], crate::kernels::q8::Q8_SHARED)
    }
}

/// NCHW f32 → padded NHWC (pad on all sides, `spare` extra right columns),
/// the storage layout `ConvPlan::dispatch` reads. Host helper for tests and
/// the first frame; the executor keeps activations in this layout.
pub fn nchw_to_padded_nhwc(x: &[f32], n: usize, c: usize, h: usize, w: usize, pad: usize, spare: usize, cpad: usize) -> Vec<f32> {
    let (hp, wp, cs) = (h + 2 * pad, w + 2 * pad + spare, cpad.max(c));
    let img = hp * wp * cs;
    let mut out = vec![0.0f32; n * img];
    for i in 0..n {
        for ic in 0..c {
            for r in 0..h {
                let src = ((i * c + ic) * h + r) * w;
                let dst = i * img + ((r + pad) * wp + pad) * cs;
                for cc in 0..w {
                    out[dst + cc * cs + ic] = x[src + cc];
                }
            }
        }
    }
    out
}

/// NHWC (with `pad` border) → NCHW f32, host helper for checks.
pub fn padded_nhwc_to_nchw(y: &[f32], n: usize, c: usize, h: usize, w: usize, pad: usize) -> Vec<f32> {
    let (hp, wp) = (h + 2 * pad, w + 2 * pad);
    let img = hp * wp * c;
    let mut out = vec![0.0f32; n * c * h * w];
    for i in 0..n {
        for r in 0..h {
            for cc in 0..w {
                let src = i * img + ((r + pad) * wp + cc + pad) * c;
                for ic in 0..c {
                    out[((i * c + ic) * h + r) * w + cc] = y[src + ic];
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Geometries of the kinds the executor plans: strides, 1x1, asymmetric pads, a channel
    /// slice read from and written into wider buffers.
    fn cases() -> Vec<(ConvGeom, Storage, Storage)> {
        let case = |geom: ConvGeom, cs: usize, ocs: usize| {
            let (oh, ow) = geom.out_hw();
            let input = Storage { c: geom.cin, cs, h: geom.h, w: geom.w, pad: geom.max_pad(), spare: geom.spare_cols() };
            let output = Storage { c: geom.cout, cs: ocs, h: oh, w: ow, pad: 1, spare: 0 };
            (geom, input, output)
        };
        vec![
            case(ConvGeom::square(16, 40, 40, 32, 3, 2, 1), 16, 32),
            case(ConvGeom::square(64, 48, 48, 64, 3, 1, 1), 64, 64),
            case(ConvGeom::square(128, 12, 20, 256, 1, 1, 0), 128, 256),
            case(ConvGeom { cin: 32, h: 9, w: 30, cout: 48, kh: 3, kw: 3, sh: 2, sw: 1, pads: [1, 1, 0, 1] }, 64, 96),
        ]
    }

    const VARIANTS: [ConvVariant; 14] = [ConvVariant::Narrow { m: 16, k: 32, stages: 2, fused: true },
        ConvVariant::Narrow { m: 32, k: 64, stages: 2, fused: false },ConvVariant::Deep { m: 64, k: 64, stages: 5, fused: true },
        ConvVariant::Deep { m: 128, k: 32, stages: 3, fused: false },ConvVariant::DirectFused, ConvVariant::DirectSplit, ConvVariant::Gemm(128), ConvVariant::Gemm(64),
        ConvVariant::Gemm(32), ConvVariant::GemmFused(128), ConvVariant::GemmFused(64), ConvVariant::GemmFused(32),
        ConvVariant::Small { m: 64, n: 32, fused: false }, ConvVariant::Small { m: 32, n: 64, fused: true }];

    /// The parameters of `entry` in `source`, as written.
    fn params<'a>(source: &'a str, entry: &str) -> Vec<&'a str> {
        let at = source.find(&format!(" {entry}(")).unwrap_or_else(|| panic!("no {entry}"));
        let rest = &source[at..];
        rest[rest.find('(').unwrap() + 1..rest.find(')').unwrap()].split(',').map(str::trim).collect()
    }

    /// A specialised kernel is launched under the hazards declared for the conv, which are
    /// those of the generic kernel: so it must be that kernel. Its entry has the same name and
    /// parameters, the only buffer it may write is `y`, and with the assigned constants (and
    /// the pragma that keeps the K loop) taken out again its text is the generic text, so it
    /// has no memory access, scratch or table of its own.
    #[test]
    fn the_tile_grid_steps_along_the_longer_side_fastest() {
        // more rows than columns: columns in x, so that neighbouring blocks share rows
        assert_eq!(cnn::igemm_grid(51200, 512, 128, 64), [8, 400, 1]);
        assert_eq!(cnn::igemm_grid(300, 512, 128, 64), [3, 8, 1]);
        // more rows of tiles than 16 bits hold: rows stay in x
        assert_eq!(cnn::igemm_grid(0x10000 * 32, 64, 32, 32), [0x10000, 2, 1]);
    }

    #[test]
    fn specialized_kernels_touch_what_the_generic_ones_do() {
        let family = cnn_family();
        for (geom, input, output) in cases() {
            for variant in VARIANTS {
                for (act, has_bias) in [(1, true), (0, false)] {
                    let (source, entry) = specialized_source(&geom, &input, &output, variant, act, has_bias);
                    let wanted = match variant {
                        ConvVariant::DirectFused if act != 0 || has_bias => "cnn_conv_fused_f16".to_string(),
                        ConvVariant::DirectFused | ConvVariant::DirectSplit => "cnn_conv_f16".to_string(),
                        v => {
                            let ((bm, bn, _), (bk, stages)) = (v.tile().unwrap(), v.depth());
                            cnn::igemm_entry(bm, bn, bk, stages, v.warp_rows())
                        }
                    };
                    assert_eq!(entry, wanted);
                    let signature = params(&source, &entry);
                    assert_eq!(signature, params(family, &entry), "{entry}");
                    let written: Vec<&str> = signature.iter().filter(|p| p.contains('*') && !p.starts_with("const ")).copied().collect();
                    assert_eq!(written, ["__half* y"], "{entry}");

                    // the assignments: every `int` argument but the image count, no buffer
                    let assigned: Vec<&str> = source.lines().filter(|l| l.starts_with("    ") && l.contains(" = (int)") && l.ends_with("u;"))
                        .map(|l| l.trim().split(' ').next().unwrap()).collect();
                    let dynamic = if entry.starts_with("cnn_igemm") { "M" } else { "nimg" };
                    let ints: Vec<&str> = signature.iter().filter_map(|p| p.strip_prefix("int ")).filter(|&n| n != dynamic).collect();
                    assert_eq!(assigned, ints, "{entry}");

                    let plain: String = source.lines().filter(|l| !(l.contains(" = (int)") && l.ends_with("u;")) && l.trim() != "#pragma unroll 1")
                        .map(|l| format!("{l}\n")).collect();
                    let entry_at = plain.find("extern \"C\"").unwrap();
                    let body = &plain[entry_at..];
                    assert!(family.contains(body.trim_end()), "{entry}: the entry differs from the generic one");
                    if let Some(template) = plain.find("#define G1_BK") {
                        assert!(family.contains(&plain[template..entry_at]), "{entry}: the body differs from the generic one");
                    }
                    assert_eq!(source.matches("__global__").count(), 1);
                    assert!(!source.contains("__constant__"));
                }
            }
        }
    }

    fn cnn_family() -> &'static str { crate::kernels::family_source("cnn").unwrap() }

    /// One specialised kernel serves any number of images: the constant left to the launch is
    /// the only one that depends on it. Another one would be compiled in as for no image.
    #[test]
    fn only_the_dynamic_constant_depends_on_the_image_count() {
        for (geom, input, output) in cases() {
            let differing = |a: &[u32], b: &[u32]| (0..a.len()).filter(|&i| a[i] != b[i]).collect::<Vec<_>>();
            let direct = |n| direct_consts(&geom, &input, &output, n, 1, true);
            let gemm = |n| gemm_consts(&geom, &input, &output, n, 1, true);
            for n in [1, 8, 32] {
                assert_eq!(differing(&direct(0), &direct(n)), [7]);
                assert_eq!(differing(&gemm(0), &gemm(n)), [0]);
            }
        }
    }

    /// The tables a conv declares as read are every buffer of its own that it launches with.
    #[test]
    fn the_declared_tables_are_the_plans_buffers() {
        let source = include_str!("conv.rs");
        let source = &source[..source.find("#[cfg(test)]").unwrap()];
        // both plans (the float conv and the int8 one) declare their own tables
        let tables: String = source.split("pub fn tables(").skip(1)
            .map(|t| &t[..t.find("\n    }\n").unwrap()]).collect();
        assert_eq!(source.matches("pub fn tables(").count(), 2);
        let dispatch = &source[source.find("pub fn dispatch_at(").unwrap()..source.find("/// NCHW f32").unwrap()];
        let mut named = 0;
        for (prefix, owner) in [("(&self.", "&self."), ("(&gp.", "&gp.")] {
            for use_of in dispatch.split(prefix).skip(1) {
                let field: String = use_of.chars().take_while(|c| c.is_alphanumeric()).collect();
                // `dummy` stands in for an output that is absent; a launch may be handed it to
                // write to, so it is not a buffer the plan only reads and is rightly undeclared.
                if field == "dummy" { continue }
                assert!(tables.contains(&format!("{owner}{field}")), "{field} is launched with and not declared");
                named += 1;
            }
        }
        assert!(named >= 8, "{named}");
    }

    #[test]
    fn every_deep_tile_has_its_entry_and_its_memory() {
        for (m, k, stages) in DEEP {
            let entry = cnn::igemm_entry(m, 32, k, stages, 2);
            assert!(cnn_family().contains(&format!(" {entry}(")), "{entry}");
            assert!(gemm_shared(m, 32, k, stages) <= 99 * 1024, "{entry}");
        }
    }

    #[test]
    fn every_narrow_tile_has_its_entry_with_its_block_size() {
        for (m, k, stages) in NARROW {
            let entry = cnn::igemm_entry(m, 32, k, stages, 1);
            let threads = cnn::igemm_threads(m, 1);
            assert!(cnn_family().contains(&format!("__launch_bounds__({threads}, 1) {entry}(")), "{entry}");
            assert!(gemm_shared(m, 32, k, stages) <= 99 * 1024, "{entry}");
        }
    }

    /// f16 sums are another instantiation of the same body: same entry name, parameters and
    /// launch, with the flag as the one difference in the entry.
    #[test]
    fn f16_sums_change_only_the_template_flag() {
        for (geom, input, output) in cases() {
            for variant in VARIANTS.into_iter().filter(|v| v.tile().is_some()) {
                let bn = variant.tile().unwrap().1;
                let (wide, entry) = shape_source(&geom, &input, &output, variant, 1, true, true);
                let (narrow, same) = specialized_source(&geom, &input, &output, variant, 1, true);
                assert_eq!(entry, same);
                assert_eq!(params(&wide, &entry), params(&narrow, &entry));
                assert!(wide.contains(", true>(x, w, y,"), "{entry}");
                assert_eq!(wide.split("extern \"C\"").next(), narrow.split("extern \"C\"").next());
                let (generic, _) = tile_source(variant, bn, true, &[]);
                assert!(!generic.contains(" = (int)"));
            }
        }
    }

    /// The general half matmul gives the bytes of the one compiled for a shape; prints both times.
    #[test]
    #[ignore = "needs a CUDA device, and libnvrtc or a filled cache"]
    fn the_general_half_matmul_gives_the_same_bytes() {
        let g = CudaGpu::new(0).unwrap();
        let mut state = 7u32;
        let mut noise = move || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / (1 << 23) as f32 - 1.0
        };
        // m, n, k as the released models and LoRA ranks have them, and uneven ones
        for (m, n, k, with_bias) in [(4096usize, 3840usize, 3840usize, false), (4096, 10240, 3840, true), (4608, 27648, 3072, false), (4608, 3072, 12288, false),
                                     (1560, 14336, 3072, true), (4096, 16, 3840, false), (300, 200, 96, true), (1, 8, 32, true), (257, 132, 2560, false)] {
            let half = |v: Vec<f32>| v.iter().flat_map(|v| half::f16::from_f32(*v).to_le_bytes()).collect::<Vec<u8>>();
            let x = g.upload_bytes(&half((0..m * k).map(|_| noise()).collect())).unwrap();
            // the tile reads 128 rows of weights at a time
            let w = g.upload_bytes(&half((0..n.div_ceil(128) * 128 * k).map(|_| noise() * 0.05).collect())).unwrap();
            let b = g.upload_bytes(&(0..n.div_ceil(128) * 128).flat_map(|_| noise().to_le_bytes()).collect::<Vec<u8>>()).unwrap();
            let bias = with_bias.then_some(&b);
            let mut got = Vec::new();
            for shape in [Some((n, k, with_bias)), None] {
                let (source, entry) = matmul_half_source(shape, false);
                let f = g.kept_pipeline(intern(source), &entry).unwrap();
                let y = g.alloc_bytes(m * n * 4).unwrap();
                let run = |times: usize| {
                    (0..times).for_each(|_| launch_half(&g, &f, &x, &w, &y, bias, m, n, k).unwrap());
                    g.read_bytes(&y, 0, &mut [0; 4]).unwrap();
                };
                run(1);
                let best = (0..5).map(|_| { let t = std::time::Instant::now(); run(8); t.elapsed().as_secs_f64() / 8.0 }).fold(f64::MAX, f64::min);
                let mut out = vec![0u8; m * n * 4];
                g.read_bytes(&y, 0, &mut out).unwrap();
                assert!(out.iter().any(|&v| v != 0));
                got.push((out, best * 1e3));
            }
            println!("{m} x {k} x {n}, bias {with_bias}: {:.3} ms for the shape, {:.3} ms general", got[0].1, got[1].1);
            assert!(got[0].0 == got[1].0, "{m} x {k} x {n}: other bytes");
        }
    }

    /// Every argument but the image count is replaced by its value, in both kernel forms.
    #[test]
    fn specialized_sources_fix_the_geometry() {
        let geom = ConvGeom::square(16, 40, 40, 32, 3, 2, 1);
        let input = Storage { c: 16, cs: 16, h: 40, w: 40, pad: 1, spare: geom.spare_cols() };
        let output = Storage { c: 32, cs: 32, h: 20, w: 20, pad: 1, spare: 1 };
        let (s, entry) = specialized_source(&geom, &input, &output, ConvVariant::DirectFused, 1, true);
        assert_eq!(entry, "cnn_conv_fused_f16");
        assert!(s.contains("    c16 = (int)9u;\n") && s.contains("    act = (int)1u;\n"));
        assert!(!s.contains("    nimg = (int)"));
        assert_eq!(s.matches("__global__").count(), 1);
        let (s, entry) = specialized_source(&geom, &input, &output, ConvVariant::Gemm(64), 1, true);
        assert_eq!(entry, "cnn_igemm64x2_f16");
        assert!(s.contains("    K = (int)144u;\n") && s.contains("    act = (int)0u;\n"));
        assert!(!s.contains("    M = (int)"));
        assert_eq!(s.matches("__global__").count(), 1);
    }

    /// The `Tn` variant: its entry is the 256-thread block with f16 sums, whatever the activation, and a
    /// launch needs the unpadded shared rows of 3 stages.
    #[test]
    fn the_tn_variant_is_one_block_of_256_threads_with_f16_sums() {
        let v = ConvVariant::Tn { fused: true };
        assert_eq!(v.tile(), Some((256, 128, true)));
        assert_eq!(gemm_shared(256, 128, 32, 3), 3 * 384 * 64);
        let (source, entry) = tile_source(v, 128, true, &[("N", 512), ("ntaps", 1)]);
        assert_eq!(entry, "cnn_igemm256m128k32s3_f16");
        assert!(source.contains("__launch_bounds__(256, 1) cnn_igemm256m128k32s3_f16("));
        assert!(source.contains("cnn_igemm_tn_body<true>(") && source.contains("    ntaps = (int)1u;\n"));
        assert_eq!(source.matches("__global__").count(), 1);
    }
}
