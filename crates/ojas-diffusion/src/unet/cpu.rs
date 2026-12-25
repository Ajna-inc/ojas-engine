//! The UNet's operators on the host: what the device kernels are checked against.

use anyhow::{ensure, Result};
use ojas_cpu::cpu_cnn::{gemm_nt, Act};

use super::{AttnDef, Backend, LinDef};
use crate::mmdit::{attention, threads};
use crate::source::Values;
use crate::textenc::clip::{gelu, layer_norm};
use crate::vae::cpu::{pixels, Cpu, Tensor};
use crate::vae::{Backend as _, ConvDef, NormDef, Shape};

pub struct Lin {
    weight: Vec<f32>,
    bias: Option<Vec<f32>>,
    n: usize,
    k: usize,
}

impl Lin {
    fn new(def: LinDef) -> Result<Self> {
        let weight = match def.weight {
            Values::Float(v) => v,
            Values::Half(b) => b.as_chunks::<2>().0.iter().map(|&c| crate::source::half(u16::from_le_bytes(c))).collect(),
        };
        ensure!(weight.len() == def.n * def.k && def.bias.as_ref().is_none_or(|b| b.len() == def.n), "a matrix of {} values is not {}x{}", weight.len(), def.n, def.k);
        Ok(Lin { weight, bias: def.bias, n: def.n, k: def.k })
    }

    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let m = x.len() / self.k;
        let mut out = vec![0.0; m * self.n];
        gemm_nt(x, &self.weight, self.bias.as_deref(), m, self.k, self.n, Act::None, threads(), &mut out);
        out
    }
}

pub struct Attn {
    q: Lin,
    k: Lin,
    v: Lin,
    out: Lin,
    heads: usize,
}

pub struct LayerNorm {
    weight: Vec<f32>,
    bias: Vec<f32>,
    eps: f32,
}

fn with_channels(x: &Tensor, data: Vec<f32>, c: usize) -> Tensor {
    Tensor { data, shape: Shape { c, ..x.shape } }
}

impl Backend for Cpu {
    type Lin = Lin;
    type Attn = Attn;
    type LayerNorm = LayerNorm;

    fn lin_def(&self, def: LinDef) -> Result<Lin> {
        Lin::new(def)
    }

    fn attn_def(&self, def: AttnDef) -> Result<Attn> {
        Ok(Attn { q: Lin::new(def.q)?, k: Lin::new(def.k)?, v: Lin::new(def.v)?, out: Lin::new(def.out)?, heads: def.heads })
    }

    fn layer_norm_def(&self, weight: Vec<f32>, bias: Vec<f32>, eps: f32) -> Result<LayerNorm> {
        Ok(LayerNorm { weight, bias, eps })
    }

    fn linear(&self, x: &Tensor, lin: &Lin) -> Result<Tensor> {
        ensure!(x.shape.c == lin.k, "{} channels into a matrix of {}", x.shape.c, lin.k);
        Ok(with_channels(x, lin.apply(&x.data), lin.n))
    }

    fn silu(&self, mut x: Tensor) -> Result<Tensor> {
        crate::mmdit::silu(&mut x.data);
        Ok(x)
    }

    fn image_norm(&self, x: &Tensor, shift: Option<&Tensor>, norm: &NormDef, silu: bool, next: Option<&ConvDef>) -> Result<Tensor> {
        let s = x.shape;
        let per = s.h * s.w * s.c;
        let mut data = Vec::with_capacity(x.data.len());
        for t in 0..s.t {
            let mut image = Tensor { data: x.data[t * per..(t + 1) * per].to_vec(), shape: Shape { t: 1, ..s } };
            if let Some(shift) = shift {
                ensure!(shift.shape == Shape { h: 1, w: 1, ..s }, "a shift of {:?} for {s:?}", shift.shape);
                let by = &shift.data[t * s.c..(t + 1) * s.c];
                image.data.chunks_exact_mut(s.c).for_each(|px| px.iter_mut().zip(by).for_each(|(v, b)| *v += b));
            }
            data.extend(self.norm(&image, norm, silu, next)?.data);
        }
        Ok(Tensor { data, shape: s })
    }

    fn layer_norm(&self, x: &Tensor, norm: &LayerNorm) -> Result<Tensor> {
        ensure!(x.shape.c == norm.weight.len(), "a layer norm of {} over {}", norm.weight.len(), x.shape.c);
        Ok(with_channels(x, layer_norm(&x.data, &norm.weight, &norm.bias, norm.eps), x.shape.c))
    }

    fn attend(&self, x: &Tensor, context: Option<&Tensor>, a: &Attn) -> Result<Tensor> {
        let from = context.unwrap_or(x);
        ensure!(from.shape.t == x.shape.t && x.shape.c == a.q.k && from.shape.c == a.k.k, "{:?} attending to {:?}", x.shape, from.shape);
        let rows = |x: &Tensor| x.shape.h * x.shape.w * x.shape.c;
        let head = a.q.n / a.heads;
        let mut data = Vec::with_capacity(x.data.len());
        for (x, from) in x.data.chunks_exact(rows(x)).zip(from.data.chunks_exact(rows(from))) {
            data.extend(a.out.apply(&attention(&a.q.apply(x), &a.k.apply(from), &a.v.apply(from), a.heads, a.heads, head, 0)));
        }
        Ok(with_channels(x, data, a.out.n))
    }

    fn feed_forward(&self, x: &Tensor, up: &Lin, down: &Lin) -> Result<Tensor> {
        ensure!(up.n == 2 * down.k, "{} values to gate {}", up.n, down.k);
        let both = up.apply(&x.data);
        let hidden: Vec<f32> = both.chunks_exact(up.n).flat_map(|row| (0..down.k).map(|i| row[i] * gelu(row[down.k + i]))).collect();
        Ok(with_channels(x, down.apply(&hidden), down.n))
    }

    fn concat_channels(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        ensure!(Shape { c: 0, ..a.shape } == Shape { c: 0, ..b.shape }, "{:?} beside {:?}", a.shape, b.shape);
        let data = a.data.chunks_exact(a.shape.c).zip(b.data.chunks_exact(b.shape.c)).flat_map(|(a, b)| a.iter().chain(b).copied()).collect();
        Ok(with_channels(a, data, a.shape.c + b.shape.c))
    }

    fn upsample_to(&self, x: &Tensor, h: usize, w: usize, _next: Option<&ConvDef>) -> Result<Tensor> {
        let s = x.shape;
        ensure!(h.div_ceil(2) == s.h && w.div_ceil(2) == s.w, "{s:?} does not double to {h}x{w}");
        let mut out = Tensor::zeros(Shape { h, w, ..s });
        pixels(&mut out.data, s.c, |p, px| {
            let (t, y, z) = (p / (h * w), p / w % h, p % w);
            px.copy_from_slice(&x.data[((t * s.h + y / 2) * s.w + z / 2) * s.c..][..s.c]);
        });
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use ojas_formats::safetensors::{SafeIndex, SafeTensors};

    use crate::source::Source;
    use crate::unet::{Control, Heads, Input, UNet};
    use crate::vae::cpu::Cpu;

    /// Every `unet_*` case of the folder `tools/unet/reference.py` writes (`OJAS_UNET_REF`).
    #[test]
    #[ignore = "needs the folder tools/unet/reference.py writes (OJAS_UNET_REF)"]
    fn the_networks_match_the_published_modules() {
        let dir = std::env::var("OJAS_UNET_REF").expect("OJAS_UNET_REF");
        for (case, heads) in [("unet_sd15", Heads::Count(8)), ("unet_sdxl", Heads::Width(64))] {
            let r = SafeTensors::open(&format!("{dir}/{case}.ref.safetensors")).unwrap();
            let w = Source::under(Arc::new(SafeIndex::open_file(format!("{dir}/{case}.safetensors")).unwrap()), "model.diffusion_model.").unwrap();
            let net = UNet::load(&Cpu, &w, Some(heads)).unwrap();
            for run in 0..2 {
                let f = |n: &str| r.f32(&format!("{run}.{n}")).unwrap();
                let shape = r.shape(&format!("{run}.latent")).unwrap();
                let (latent, steps, context, vector) = (f("latent"), f("steps"), f("context"), r.f32(&format!("{run}.vector")).ok());
                let got = net.predict(&Cpu, &Input { latent: &latent, batch: shape[0], height: shape[2], width: shape[3], steps: &steps, context: &context, vector: vector.as_deref() }).unwrap();
                let e = crate::rel_l2(&got, &f("out"));
                eprintln!("{case} {shape:?}: rel-L2 {e:.2e}");
                assert!(e < 1e-4, "{case}: {e}");

                // the same with what a ControlNet adds, in some places and not others
                let n = r.names().filter(|k| k.starts_with(&format!("{run}.ctl.res.")) || k.starts_with(&format!("{run}.ctl.in."))).count();
                if n > 0 {
                    let blocks = w.count("input_blocks");
                    let place = |k: String| r.f32(&k).ok();
                    let input: Vec<Option<Vec<f32>>> = (0..blocks).map(|i| place(format!("{run}.ctl.in.{i}"))).collect();
                    let output: Vec<Option<Vec<f32>>> = (0..blocks).map(|j| place(format!("{run}.ctl.res.{j}"))).collect();
                    let middle = place(format!("{run}.ctl.mid"));
                    let control = Control { input: input.iter().map(|v| v.as_deref()).collect(), middle: middle.as_deref(), output: output.iter().map(|v| v.as_deref()).collect() };
                    let got = net.predict_with(&Cpu, &Input { latent: &latent, batch: shape[0], height: shape[2], width: shape[3], steps: &steps, context: &context, vector: vector.as_deref() }, Some(&control)).unwrap();
                    let moved = crate::rel_l2(&got, &f("out"));
                    let e = crate::rel_l2(&got, &f("ctl.out"));
                    eprintln!("{case} {shape:?} with control: rel-L2 {e:.2e} (the control moves the answer by {moved:.2})");
                    assert!(moved > 0.05 && e < 1e-4, "{case} with control: {e}");
                }
            }
        }
    }

    /// The small ControlNets of `tools/unet/reference.py` in both of their layouts against the reference implementation's `cldm`.
    #[test]
    #[ignore = "needs the folder tools/unet/reference.py writes (OJAS_UNET_REF)"]
    fn controlnets_match_the_published_module() {
        use crate::unet::control;

        let dir = std::env::var("OJAS_UNET_REF").expect("OJAS_UNET_REF");
        for (case, heads) in [("control_sd15", Heads::Count(8)), ("control_sdxl", Heads::Width(64))] {
            let r = SafeTensors::open(&format!("{dir}/{case}.ref.safetensors")).unwrap();
            let f = |n: &str| r.f32(n).unwrap();
            let shape = r.shape("latent").unwrap();
            let (latent, steps, context, vector, hint) = (f("latent"), f("steps"), f("context"), r.f32("vector").ok(), f("hint"));
            let input = Input { latent: &latent, batch: shape[0], height: shape[2], width: shape[3], steps: &steps, context: &context, vector: vector.as_deref() };
            for layout in ["", "_diffusers"] {
                let w = control::source(Arc::new(SafeIndex::open_file(format!("{dir}/{case}{layout}.safetensors")).unwrap())).unwrap();
                let net = UNet::load(&Cpu, &w, Some(heads)).unwrap();
                assert!(net.is_control());
                let got = net.control_residuals(&Cpu, &input, &hint).unwrap();
                assert_eq!(got.len(), r.names().filter(|n| n.starts_with("out.")).count());
                for (i, (values, sides)) in got.iter().enumerate() {
                    let want = f(&format!("out.{i}"));
                    assert_eq!(r.shape(&format!("out.{i}")).unwrap()[1..], sides[..], "{case}{layout} output {i}");
                    let e = crate::rel_l2(values, &want);
                    assert!(e < 1e-4, "{case}{layout} output {i}: {e}");
                }
                let worst = got.iter().enumerate().map(|(i, (v, _))| crate::rel_l2(v, &f(&format!("out.{i}")))).fold(0.0, f64::max);
                eprintln!("{case}{layout}: {} residuals, worst rel-L2 {worst:.2e}", got.len());
            }
        }
    }

    /// A released ControlNet file (OJAS_CONTROL_FILE) loads and gives finite residuals of the shapes its zero convolutions say.
    #[test]
    #[ignore = "needs a ControlNet file (OJAS_CONTROL_FILE)"]
    fn a_released_controlnet_loads() {
        use crate::unet::control;

        let path = std::env::var("OJAS_CONTROL_FILE").expect("OJAS_CONTROL_FILE");
        let w = control::source(Arc::new(SafeIndex::open_file(&path).unwrap())).unwrap();
        let net = UNet::load(&Cpu, &w, None).unwrap();
        assert!(net.is_control());
        let (h, wd) = (4, 4);
        let latent = vec![0.1f32; 4 * h * wd];
        let hint = vec![0.5f32; 3 * 64 * h * wd];
        let context = vec![0.0f32; 77 * 2048];
        let vector = vec![0.1f32; 2816];
        let input = Input { latent: &latent, batch: 1, height: h, width: wd, steps: &[500.0], context: &context, vector: net.config.vector.map(|_| &vector[..]) };
        let got = net.control_residuals(&Cpu, &input, &hint).unwrap();
        for (i, (v, s)) in got.iter().enumerate() {
            assert!(v.iter().all(|x| x.is_finite()), "residual {i}");
            eprintln!("residual {i}: {s:?} mean abs {:.4}", v.iter().map(|x| x.abs()).sum::<f32>() / v.len() as f32);
        }
    }

    /// Every name the stock nodes find a layer by in a LoRA file, from the same folder.
    #[test]
    #[ignore = "needs the folder tools/unet/reference.py writes (OJAS_UNET_REF)"]
    fn adapters_find_their_layers() {
        let dir = std::env::var("OJAS_UNET_REF").expect("OJAS_UNET_REF");
        for case in ["unet_sd15", "unet_sdxl"] {
            let w = Source::under(Arc::new(SafeIndex::open_file(format!("{dir}/{case}.safetensors")).unwrap()), "model.diffusion_model.").unwrap();
            let ours = crate::unet::adapter_names(&w);
            let theirs: std::collections::HashMap<String, String> = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/{case}.names.json")).unwrap()).unwrap();
            // the stock table also has layers other models of the family have; those stay unknown
            let wrong: Vec<_> = theirs.iter().filter(|(k, v)| ours.get(*k) != Some(*v).filter(|v| w.has(&format!("{v}.weight")))).map(|(k, v)| (k, v, ours.get(k))).collect();
            assert!(theirs.len() > 1000 && wrong.is_empty(), "{case}: {} of {} differ: {:?}", wrong.len(), theirs.len(), &wrong[..wrong.len().min(12)]);
        }
    }
}
