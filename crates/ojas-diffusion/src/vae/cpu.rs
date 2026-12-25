//! The autoencoders' operators on the host, written from the published modules: what the
//! device kernels are checked against.

use anyhow::{ensure, Result};

use super::{Backend, ConvDef, NormDef, Shape};

#[derive(Clone)]
pub struct Tensor {
    pub data: Vec<f32>,
    pub shape: Shape,
}

impl Tensor {
    pub(crate) fn zeros(shape: Shape) -> Self {
        Tensor { data: vec![0.0; shape.len()], shape }
    }

    fn pixel(&self, t: usize, y: usize, x: usize) -> usize {
        ((t * self.shape.h + y) * self.shape.w + x) * self.shape.c
    }
}

/// The host backend.
pub struct Cpu;

/// Split `out` into pixels of `c` values and fill them on every core.
pub(crate) fn pixels(out: &mut [f32], c: usize, each: impl Fn(usize, &mut [f32]) + Sync) {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let share = (out.len() / c).div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (n, part) in out.chunks_mut(share * c).enumerate() {
            let each = &each;
            s.spawn(move || part.chunks_exact_mut(c).enumerate().for_each(|(i, px)| each(n * share + i, px)));
        }
    });
}

impl Backend for Cpu {
    type T = Tensor;
    type Conv = ConvDef;
    type Norm = NormDef;

    fn conv_def(&self, def: ConvDef) -> Result<ConvDef> {
        Ok(def)
    }

    fn norm_def(&self, def: NormDef) -> Result<NormDef> {
        Ok(def)
    }

    fn upload(&self, x: &[f32], shape: Shape) -> Result<Tensor> {
        ensure!(x.len() == shape.len(), "{} values for {shape:?}", x.len());
        Ok(Tensor { data: x.to_vec(), shape })
    }

    fn download(&self, x: &Tensor) -> Result<Vec<f32>> {
        Ok(x.data.clone())
    }

    fn shape(&self, x: &Tensor) -> Shape {
        x.shape
    }

    fn conv(&self, x: &Tensor, conv: &ConvDef, history: Option<&mut Option<Tensor>>) -> Result<Tensor> {
        let [cout, cin, kt, kh, kw] = conv.dims;
        ensure!(x.shape.c == cin, "{} channels into a convolution of {cin}", x.shape.c);
        let s = x.shape;
        let lead = if conv.stride_t == 1 { kt - 1 } else { 0 };
        let mut input = Tensor::zeros(Shape { t: s.t + lead, ..s });
        let plane = s.h * s.w * s.c;
        input.data[lead * plane..].copy_from_slice(&x.data);
        if let Some(history) = history {
            if let Some(h) = history.as_ref() {
                ensure!(h.shape == Shape { t: lead, ..s }, "a history of {:?} before {s:?}", h.shape);
                input.data[..lead * plane].copy_from_slice(&h.data);
            }
            if lead > 0 {
                let keep = input.data[s.t * plane..].to_vec();
                *history = Some(Tensor { data: keep, shape: Shape { t: lead, ..s } });
            }
        }
        let (before, after) = conv.border();
        ensure!(input.shape.t >= kt, "{} frames for a kernel of {kt}", input.shape.t);
        let side = |n: usize| (n + before + after - kh) / conv.stride + 1;
        let out_shape = Shape::new((input.shape.t - kt) / conv.stride_t + 1, side(s.h), side(s.w), cout);
        let mut out = Tensor::zeros(out_shape);
        let taps = kt * kh * kw;
        // weights as [out][tap][in]
        let mut w = vec![0.0f32; conv.weight.len()];
        for o in 0..cout {
            for i in 0..cin {
                for t in 0..taps {
                    w[(o * taps + t) * cin + i] = conv.weight[(o * cin + i) * taps + t];
                }
            }
        }
        pixels(&mut out.data, cout, |p, px| {
            let (t, y, z) = (p / (out_shape.h * out_shape.w), p / out_shape.w % out_shape.h, p % out_shape.w);
            px.copy_from_slice(&conv.bias);
            for dt in 0..kt {
                for dy in 0..kh {
                    for dz in 0..kw {
                        let (row, column) = ((y * conv.stride + dy) as isize - before as isize, (z * conv.stride + dz) as isize - before as isize);
                        if row < 0 || column < 0 || row >= s.h as isize || column >= s.w as isize {
                            continue;
                        }
                        let at = input.pixel(t * conv.stride_t + dt, row as usize, column as usize);
                        let tap = (dt * kh + dy) * kw + dz;
                        for (o, v) in px.iter_mut().enumerate() {
                            let w = &w[(o * taps + tap) * cin..][..cin];
                            *v += w.iter().zip(&input.data[at..at + cin]).map(|(a, b)| a * b).sum::<f32>();
                        }
                    }
                }
            }
        });
        Ok(out)
    }

    fn norm(&self, x: &Tensor, norm: &NormDef, silu: bool, _next: Option<&ConvDef>) -> Result<Tensor> {
        let c = x.shape.c;
        let mut out = x.clone();
        match norm {
            NormDef::Group { weight, bias, groups, eps } => {
                ensure!(weight.len() == c, "a norm of {} channels over {c}", weight.len());
                let per = c / groups;
                for g in 0..*groups {
                    let values = || x.data.chunks_exact(c).flat_map(|px| &px[g * per..(g + 1) * per]).map(|&v| v as f64);
                    let n = (x.data.len() / c * per) as f64;
                    let mean = values().sum::<f64>() / n;
                    let var = values().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
                    let scale = 1.0 / (var as f32 + eps).sqrt();
                    for px in out.data.chunks_exact_mut(c) {
                        for k in g * per..(g + 1) * per {
                            px[k] = (px[k] - mean as f32) * scale * weight[k] + bias[k];
                        }
                    }
                }
            }
            NormDef::Rms { weight } => {
                ensure!(weight.len() == c, "a norm of {} channels over {c}", weight.len());
                let root = (c as f32).sqrt();
                for px in out.data.chunks_exact_mut(c) {
                    let norm = px.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
                    px.iter_mut().zip(weight).for_each(|(v, w)| *v = *v / norm * root * w);
                }
            }
        }
        if silu {
            out.data.iter_mut().for_each(|v| *v /= 1.0 + (-*v).exp());
        }
        Ok(out)
    }

    fn add(&self, mut a: Tensor, b: &Tensor) -> Result<Tensor> {
        ensure!(a.shape == b.shape, "{:?} + {:?}", a.shape, b.shape);
        a.data.iter_mut().zip(&b.data).for_each(|(a, b)| *a += b);
        Ok(a)
    }

    fn scale(&self, x: &Tensor, factor: f32) -> Result<Tensor> {
        let mut y = Tensor { shape: x.shape, data: x.data.clone() };
        y.data.iter_mut().for_each(|v| *v *= factor);
        Ok(y)
    }

    fn sum_scaled(&self, terms: &[(&Tensor, f32)]) -> Result<Tensor> {
        ensure!(!terms.is_empty() && terms.iter().all(|(t, _)| t.shape == terms[0].0.shape), "a sum of tensors of different shapes");
        let mut y = Tensor::zeros(terms[0].0.shape);
        for (t, f) in terms {
            y.data.iter_mut().zip(&t.data).for_each(|(y, v)| *y += f * v);
        }
        Ok(y)
    }

    fn add_scaled(&self, mut a: Tensor, b: &Tensor, factor: f32) -> Result<Tensor> {
        ensure!(a.shape == b.shape, "{:?} + {:?}", a.shape, b.shape);
        a.data.iter_mut().zip(&b.data).for_each(|(a, b)| *a += factor * b);
        Ok(a)
    }

    fn upsample(&self, x: &Tensor, _next: Option<&ConvDef>) -> Result<Tensor> {
        let s = x.shape;
        let mut out = Tensor::zeros(Shape { h: 2 * s.h, w: 2 * s.w, ..s });
        let shape = out.shape;
        pixels(&mut out.data, s.c, |p, px| {
            let (t, y, z) = (p / (shape.h * shape.w), p / shape.w % shape.h, p % shape.w);
            px.copy_from_slice(&x.data[x.pixel(t, y / 2, z / 2)..][..s.c]);
        });
        Ok(out)
    }

    fn attention(&self, q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
        let s = q.shape;
        ensure!(k.shape == s && v.shape == s, "q, k and v differ");
        let (n, c) = (s.h * s.w, s.c);
        let scale = 1.0 / (c as f32).sqrt();
        let mut out = Tensor::zeros(s);
        pixels(&mut out.data, c, |p, px| {
            let (t, i) = (p / n, p % n);
            let query = &q.data[(t * n + i) * c..][..c];
            let scores: Vec<f32> = (0..n).map(|j| scale * query.iter().zip(&k.data[(t * n + j) * c..][..c]).map(|(a, b)| a * b).sum::<f32>()).collect();
            let top = scores.iter().copied().fold(f32::MIN, f32::max);
            let weights: Vec<f32> = scores.iter().map(|s| (s - top).exp()).collect();
            let total: f32 = weights.iter().sum();
            for (j, w) in weights.iter().enumerate() {
                let w = w / total;
                px.iter_mut().zip(&v.data[(t * n + j) * c..][..c]).for_each(|(o, v)| *o += w * v);
            }
        });
        Ok(out)
    }

    fn split_frames(&self, x: &Tensor) -> Result<Tensor> {
        let s = x.shape;
        ensure!(s.c % 2 == 0, "{} channels do not split", s.c);
        let out = Shape { t: 2 * s.t, c: s.c / 2, ..s };
        let mut y = Tensor::zeros(out);
        pixels(&mut y.data, out.c, |p, px| {
            let n = s.h * s.w;
            let (t, i) = (p / n, p % n);
            px.copy_from_slice(&x.data[((t / 2) * n + i) * s.c + (t % 2) * out.c..][..out.c]);
        });
        Ok(y)
    }

    fn frames(&self, x: &Tensor, first: usize, count: usize) -> Result<Tensor> {
        ensure!(first + count <= x.shape.t, "frames {first}+{count} of {}", x.shape.t);
        let plane = x.shape.h * x.shape.w * x.shape.c;
        Ok(Tensor { data: x.data[first * plane..(first + count) * plane].to_vec(), shape: Shape { t: count, ..x.shape } })
    }

    fn concat_frames(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        ensure!(Shape { t: 0, ..a.shape } == Shape { t: 0, ..b.shape }, "{:?} and {:?}", a.shape, b.shape);
        let mut data = a.data.clone();
        data.extend_from_slice(&b.data);
        Ok(Tensor { data, shape: Shape { t: a.shape.t + b.shape.t, ..a.shape } })
    }

    fn dup_up(&self, x: &Tensor, c: usize, ft: usize, fs: usize, skip: usize) -> Result<Tensor> {
        let s = x.shape;
        let factor = ft * fs * fs;
        ensure!(c * factor % s.c == 0 && skip < ft * s.t, "{} channels do not repeat into {c} x {factor}", s.c);
        let repeats = c * factor / s.c;
        let out = Shape::new(ft * s.t - skip, fs * s.h, fs * s.w, c);
        let mut y = Tensor::zeros(out);
        pixels(&mut y.data, c, |p, px| {
            let (t, row, column) = (p / (out.h * out.w) + skip, p / out.w % out.h, p % out.w);
            let at = x.pixel(t / ft, row / fs, column / fs);
            let sub = ((t % ft) * fs + row % fs) * fs + column % fs;
            px.iter_mut().enumerate().for_each(|(k, v)| *v = x.data[at + (k * factor + sub) / repeats]);
        });
        Ok(y)
    }

    fn avg_down(&self, x: &Tensor, c: usize, ft: usize, fs: usize) -> Result<Tensor> {
        let s = x.shape;
        let factor = ft * fs * fs;
        ensure!(s.c * factor % c == 0 && s.h % fs == 0 && s.w % fs == 0, "{s:?} does not fold into {c}");
        let group = s.c * factor / c;
        let lead = (ft - s.t % ft) % ft;
        let out = Shape::new((s.t + lead) / ft, s.h / fs, s.w / fs, c);
        let mut y = Tensor::zeros(out);
        pixels(&mut y.data, c, |p, px| {
            let (t, row, column) = (p / (out.h * out.w), p / out.w % out.h, p % out.w);
            for (k, v) in px.iter_mut().enumerate() {
                let sum: f32 = (k * group..(k + 1) * group)
                    .map(|m| {
                        let (ci, sub) = (m / factor, m % factor);
                        let frame = t * ft + sub / (fs * fs);
                        if frame < lead {
                            return 0.0;
                        }
                        x.data[x.pixel(frame - lead, row * fs + sub / fs % fs, column * fs + sub % fs) + ci]
                    })
                    .sum();
                *v = sum / group as f32;
            }
        });
        Ok(y)
    }
}

#[cfg(test)]
mod tests {
    use ojas_formats::safetensors::SafeTensors;

    use super::super::{Planar, Vae};
    use super::*;

    fn planar(r: &SafeTensors, name: &str) -> Planar {
        let s = r.shape(name).unwrap().to_vec();
        let shape = match s[..] {
            [_, c, h, w] => Shape::new(1, h, w, c),
            [_, c, t, h, w] => Shape::new(t, h, w, c),
            _ => panic!("{name}: {s:?}"),
        };
        Planar::new(r.f32(name).unwrap(), shape).unwrap()
    }

    fn close(name: &str, got: &Planar, want: &Planar, limit: f64) {
        assert_eq!(got.shape, want.shape, "{name}");
        let (n, d) = got.data.iter().zip(&want.data).fold((0.0f64, 0.0f64), |(n, d), (a, b)| (n + ((a - b) as f64).powi(2), d + (*b as f64).powi(2)));
        let error = (n / d).sqrt();
        eprintln!("{name} {:?}: rel-L2 {error:.2e}", got.shape);
        assert!(error < limit, "{name}: {error}");
    }

    /// `OJAS_VAE_REF` is a folder from `tools/vae/reference.py`: for each case the weights
    /// `<case>.safetensors` and the the reference framework modules' inputs and outputs `<case>.ref.safetensors`.
    #[test]
    #[ignore = "needs the folder tools/vae/reference.py writes (OJAS_VAE_REF)"]
    fn the_networks_match_the_published_modules() {
        let dir = std::env::var("OJAS_VAE_REF").expect("OJAS_VAE_REF");
        let mut cases: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.unwrap().file_name().into_string().ok()?.strip_suffix(".ref.safetensors").map(String::from))
            .collect();
        cases.sort();
        assert!(!cases.is_empty(), "no cases in {dir}");
        for case in cases {
            let r = SafeTensors::open(&format!("{dir}/{case}.ref.safetensors")).unwrap();
            let own = format!("{dir}/{case}.safetensors");
            // a case on a real file names it in `<case>.path`
            let file = std::fs::read_to_string(format!("{dir}/{case}.path")).map(|p| p.trim().to_string()).unwrap_or(own);
            let has = |n: &str| r.shape(n).is_ok();
            let vae = Vae::load(&Cpu, &file, has("pixels"), has("image")).unwrap();
            if has("pixels") {
                close(&format!("{case} decode"), &vae.decode(&Cpu, &planar(&r, "latent")).unwrap(), &planar(&r, "pixels"), 1e-4);
            }
            if has("image") {
                let got = vae.encode(&Cpu, &planar(&r, "image")).unwrap();
                let got = vae.latent_of(&got, None).unwrap();
                close(&format!("{case} encode"), &got, &planar(&r, "mean"), 1e-4);
            }
        }
    }
}
