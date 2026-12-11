//! The convolution kernels of a model, generic and with each conv's geometry compiled in,
//! written as cubins for disassembly. NVRTC only: no GPU is opened.
//! `conv_spec_static model.onnx batch outdir`
//!
//! Storage is the executor's usual one (a border of the largest pad, one spare column,
//! channel stride = channels, 4 for RGB); channel slices of wider buffers are not modelled.
use anyhow::{ensure, Result};
use ojas_core::conv::{ConvGeom, Storage};
use ojas_cuda::conv::{specialized_source, ConvVariant};
use ojas_vision::ir::Op;
use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::time::Instant;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() == 4, "conv_spec_static model.onnx batch outdir");
    let include = vec![format!("{}/include", std::env::var("CUDA_PATH")?)];
    let out = std::path::Path::new(&a[3]);
    std::fs::create_dir_all(out)?;
    let model = ojas_formats::onnx::load(&a[1])?;
    let mut g = ojas_vision::import(&model, &HashMap::from([("batch".into(), a[2].parse()?)]))?;
    ojas_vision::passes::optimize(&mut g);
    ojas_vision::passes::lower_for_gpu(&mut g);
    let family = ojas_cuda::kernels::family_source("cnn").expect("cnn family");
    std::fs::write(out.join("cnn.cu"), family)?;
    let t = Instant::now();
    std::fs::write(out.join("generic.cubin"), ojas_cuda::compile_cubin(family, "sm_86", &include)?)?;
    eprintln!("cnn family: {:.2} s", t.elapsed().as_secs_f64());
    let pad = g.nodes.iter().filter_map(|n| match &n.op { Op::Conv { pads, .. } => pads.iter().max().copied(), _ => None }).max().unwrap_or(0).max(1);
    // distinct dense convs: (macs, count) by geometry
    let mut convs: BTreeMap<[usize; 12], (u64, usize)> = BTreeMap::new();
    for n in &g.nodes {
        let Op::Conv { group: 1, strides, pads, act, .. } = &n.op else { continue };
        let (x, w, y) = (g.shape(n.inputs[0]), g.shape(n.inputs[1]), g.shape(n.outputs[0]));
        let cin = if g.inputs.contains(&n.inputs[0]) { x[1].div_ceil(4) * 4 } else { x[1] };
        let act = match act.map(|u| format!("{u:?}")).as_deref() {
            None => 0,
            Some("Silu") => 1,
            Some("Sigmoid") => 2,
            Some("Relu") => 3,
            Some("HardSigmoid") => 8,
            Some("HardSwish") => 9,
            _ => continue,
        };
        let key = [cin, x[2], x[3], w[0], w[2], w[3], strides[0], strides[1], pads[0] * 1000 + pads[1] * 100 + pads[2] * 10 + pads[3], act,
                   usize::from(n.inputs.len() > 2), y[0]];
        let macs = (y[0] * y[1] * y[2] * y[3] * w[1] * w[2] * w[3]) as u64;
        let e = convs.entry(key).or_default();
        e.0 += macs;
        e.1 += 1;
    }
    let mut hot: Vec<_> = convs.into_iter().collect();
    hot.sort_by_key(|(_, (m, _))| std::cmp::Reverse(*m));
    let total: u64 = hot.iter().map(|(_, (m, _))| m).sum();
    let mut index = std::fs::File::create(out.join("index.tsv"))?;
    let t = Instant::now();
    let (mut compiled, mut bytes) = (0, 0);
    for (i, (k, (macs, count))) in hot.iter().enumerate() {
        let [cin, h, w, cout, kh, kw, sh, sw, pads, act, bias, _] = *k;
        let geom = ConvGeom { cin, h, w, cout, kh, kw, sh, sw, pads: [pads / 1000, pads / 100 % 10, pads / 10 % 10, pads % 10] };
        let input = Storage { c: cin, cs: cin, h, w, pad, spare: geom.spare_cols().max(1) };
        let (oh, ow) = geom.out_hw();
        let output = Storage { c: cout, cs: cout, h: oh, w: ow, pad, spare: 1 };
        let taps = kh * kw;
        let gemm = cin % 8 == 0 && taps <= 64;
        let mut variants = vec![("fused", ConvVariant::DirectFused)];
        if gemm {
            variants.push(("gemm128f", ConvVariant::GemmFused(128)));
            variants.push(("gemm64f", ConvVariant::GemmFused(64)));
        }
        for (tag, v) in variants {
            let (source, entry) = specialized_source(&geom, &input, &output, v, act as u32, bias != 0);
            let binary = ojas_cuda::compile_cubin(&source, "sm_86", &include)?;
            compiled += 1;
            bytes += binary.len();
            std::fs::write(out.join(format!("c{i:03}-{tag}.cubin")), binary)?;
            if i == 0 {
                std::fs::write(out.join(format!("c{i:03}-{tag}.cu")), source)?;
            }
            writeln!(index, "c{i:03}-{tag}\t{entry}\t{count}\t{:.4}\t{cin}x{h}x{w}->{cout} k{kh}x{kw} s{sh} act{act} bias{bias}", *macs as f64 / total as f64)?;
        }
    }
    eprintln!("{} distinct dense convs, {compiled} specialised cubins, {bytes} bytes, {:.1} s", hot.len(), t.elapsed().as_secs_f64());
    Ok(())
}
