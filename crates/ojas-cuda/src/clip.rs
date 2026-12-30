//! CLIP's text towers on CUDA, activations in f32 over f16 weights.
//! `ojas_diffusion::textenc::clip` is the reference.

use std::collections::BTreeSet;

use anyhow::{ensure, Result};
use ojas_diffusion::source::{Source, Values};
use ojas_diffusion::textenc::clip::{self as host, layer, Encoded, Shape, Tap, EPS, HEAD, LINEARS};

use crate::ltx::{GpuLin, LtxGpu};
use crate::qwen35::{blocks, Lin, Repr};
use crate::CuBuf;

/// `act_m`'s exact GELU.
const GELU: u32 = 3;

struct Norm {
    w: CuBuf,
    b: CuBuf,
}

struct Layer {
    norms: [Norm; 2],
    /// in the order of [`LINEARS`]
    lins: [GpuLin; 6],
}

/// A tower on the device. The embeddings, of which a prompt reads a few rows, and the
/// projection stay on the host.
pub struct ClipText {
    pub shape: Shape,
    table: Vec<f32>,
    layers: Vec<Layer>,
    last: Norm,
    projection: Option<GpuLin>,
}

impl LtxGpu<'_> {
    fn clip_lin(&self, w: &Source, stem: &str) -> Result<GpuLin> {
        let name = format!("{stem}.weight");
        let s = w.shape(&name)?;
        ensure!(s.len() == 2 && s[1] % 32 == 0, "{name} is {s:?}");
        let half = match w.values(&name)? {
            Values::Half(b) => b,
            Values::Float(v) => v.iter().flat_map(|v| half::f16::from_f32(*v).to_le_bytes()).collect(),
        };
        let bias = format!("{stem}.bias");
        let bias = w.has(&bias).then(|| self.f32(&w.f32(&bias)?)).transpose()?;
        Ok(GpuLin { w: Lin { w: Repr::F16(self.gpu.upload_bytes(&half)?), n: s[0], k: s[1] }, bias, lora: Default::default() })
    }

    fn clip_norm(&self, w: &Source, stem: &str) -> Result<Norm> {
        Ok(Norm { w: self.f32(&w.f32(&format!("{stem}.weight"))?)?, b: self.f32(&w.f32(&format!("{stem}.bias"))?)? })
    }

    fn clip_layer(&self, w: &Source, i: usize) -> Result<Layer> {
        let p = layer(i);
        let lins = LINEARS.iter().map(|l| self.clip_lin(w, &format!("{p}.{l}"))).collect::<Result<Vec<_>>>()?;
        Ok(Layer {
            norms: [self.clip_norm(w, &format!("{p}.layer_norm1"))?, self.clip_norm(w, &format!("{p}.layer_norm2"))?],
            lins: lins.try_into().ok().expect("a layer's six matrices"),
        })
    }

    pub fn load_clip(&self, w: &Source) -> Result<ClipText> {
        let shape = host::shape(w)?;
        Ok(ClipText {
            shape,
            table: w.f32("text_model.embeddings.token_embedding.weight")?,
            layers: (0..shape.layers).map(|i| self.clip_layer(w, i)).collect::<Result<_>>()?,
            last: self.clip_norm(w, "text_model.final_layer_norm")?,
            projection: w.has("text_projection.weight").then(|| self.clip_lin(w, "text_projection")).transpose()?,
        })
    }

    /// Build again the layers whose tensors are in `changed` ([`Source::set_adapters`]).
    /// Returns how many there were.
    pub fn reload_clip(&self, t: &mut ClipText, w: &Source, changed: &BTreeSet<String>) -> Result<usize> {
        let mut built = 0;
        for (i, l) in t.layers.iter_mut().enumerate() {
            let p = layer(i) + ".";
            if changed.iter().any(|n| n.starts_with(&p)) {
                *l = self.clip_layer(w, i)?;
                built += 1;
            }
        }
        if changed.iter().any(|n| n.starts_with("text_model.final_layer_norm.")) {
            t.last = self.clip_norm(w, "text_model.final_layer_norm")?;
            built += 1;
        }
        if changed.contains("text_projection.weight") {
            t.projection = Some(self.clip_lin(w, "text_projection")?);
            built += 1;
        }
        if changed.contains("text_model.embeddings.token_embedding.weight") {
            t.table = w.f32("text_model.embeddings.token_embedding.weight")?;
            built += 1;
        }
        Ok(built)
    }

    fn clip_normed(&self, x: &CuBuf, n: &Norm, d: usize, rows: usize) -> Result<CuBuf> {
        let out = self.alloc(rows * d)?;
        self.k("bert_layernorm_m", &[(x, 0), (&n.w, 0), (&out, 0), (&n.b, 0)], &[d as u32, EPS.to_bits(), 1], [rows as u32, 1, 1], [256, 1, 1])?;
        Ok(out)
    }

    fn clip_mm(&self, x: &CuBuf, l: &GpuLin, rows: usize) -> Result<CuBuf> {
        let y = self.alloc(rows * l.w.n)?;
        self.mm(x, l, &y, rows)?;
        Ok(y)
    }

    /// One window of tokens through the tower.
    pub fn encode_clip(&self, t: &ClipText, w: &Source, ids: &[u32], tap: Tap) -> Result<Encoded> {
        self.encode_clip_with(t, w, ids, tap, true)
    }

    /// [`Self::encode_clip`] with the choice of the projection of the pooled state (`host::encode_with`).
    pub fn encode_clip_with(&self, t: &ClipText, w: &Source, ids: &[u32], tap: Tap, project: bool) -> Result<Encoded> {
        let s = t.shape;
        ensure!(tap.skip < s.layers, "{} layers left out of {}", tap.skip, s.layers);
        let (rows, d, heads) = (ids.len(), s.d, s.d / HEAD);
        let x = self.f32(&host::embed(w, &t.table, ids)?)?;
        let empty = self.f32(&[0.0])?;
        let mut hidden = Vec::new();
        for (i, l) in t.layers.iter().enumerate() {
            let [q, k, v, out, up, down] = &l.lins;
            let h = self.clip_normed(&x, &l.norms[0], d, rows)?;
            let (q, k, v) = (self.clip_mm(&h, q, rows)?, self.clip_mm(&h, k, rows)?, self.clip_mm(&h, v, rows)?);
            let total = rows * d;
            self.k("te_scale", &[(&q, 0)], &[total as u32, (1.0 / (HEAD as f32).sqrt()).to_bits()], [blocks(total, 256), 1, 1], [256, 1, 1])?;
            let attended = self.alloc(total)?;
            let consts = [HEAD, heads, heads, rows, rows, 1, 0].map(|v| v as u32);
            self.k("te_attention", &[(&q, 0), (&k, 0), (&v, 0), (&empty, 0), (&attended, 0)], &consts, [rows as u32, heads as u32, 1], [256, 1, 1])?;
            let add = |y: &CuBuf| self.k("na_add", &[(&x, 0), (y, 0)], &[total as u32], [blocks(total, 256), 1, 1], [256, 1, 1]);
            add(&self.clip_mm(&attended, out, rows)?)?;
            let h = self.clip_normed(&x, &l.norms[1], d, rows)?;
            let h = self.clip_mm(&h, up, rows)?;
            let inner = rows * s.ffn;
            let grid = [blocks(inner, 256), 1, 1];
            if s.quick {
                self.k("te_quick_gelu", &[(&h, 0)], &[inner as u32], grid, [256, 1, 1])?;
            } else {
                self.k("act_m", &[(&h, 0), (&h, 0)], &[inner as u32, GELU], grid, [256, 1, 1])?;
            }
            add(&self.clip_mm(&h, down, rows)?)?;
            if i + 1 + tap.skip == s.layers {
                let state = if tap.normed { &self.clip_normed(&x, &t.last, d, rows)? } else { &x };
                hidden = self.download(state, rows * d)?;
            }
        }
        let last = self.clip_normed(&x, &t.last, d, rows)?;
        let pooled = self.download(&last, rows * d)?[host::end_row(ids) * d..][..d].to_vec();
        let pooled = match t.projection.as_ref().filter(|_| project) {
            Some(p) => self.download(&self.clip_mm(&self.f32(&pooled)?, p, 1)?, p.w.n)?,
            None => pooled,
        };
        Ok(Encoded { hidden, pooled })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use ojas_diffusion::rel_l2;
    use ojas_diffusion::textenc::clip::{SD15, SDXL};
    use ojas_formats::safetensors::{SafeIndex, SafeTensors};

    use super::*;
    use crate::CudaGpu;

    /// The tiny towers of `tools/unet/reference.py` against the reference framework (`OJAS_UNET_REF`).
    #[test]
    #[ignore = "needs a CUDA device and the folder tools/unet/reference.py writes (OJAS_UNET_REF)"]
    fn the_towers_match_the_reference() {
        let dir = std::env::var("OJAS_UNET_REF").expect("OJAS_UNET_REF");
        let mut gpu = CudaGpu::new(0).unwrap();
        let g = LtxGpu::new(&mut gpu).unwrap();
        for (case, tap) in [("clip_l", SDXL), ("clip_g", SDXL), ("clip_sd15", SD15)] {
            let r = SafeTensors::open(&format!("{dir}/{case}.ref.safetensors")).unwrap();
            let w = host::source(Arc::new(SafeIndex::open_file(format!("{dir}/{case}.safetensors")).unwrap()), "te.").unwrap();
            let t = g.load_clip(&w).unwrap();
            let ids: Vec<u32> = r.f32("ids").unwrap().iter().map(|&v| v as u32).collect();
            let got = g.encode_clip(&t, &w, &ids, tap).unwrap();
            let (hidden, pooled) = (rel_l2(&got.hidden, &r.f32("hidden").unwrap()), rel_l2(&got.pooled, &r.f32("pooled").unwrap()));
            eprintln!("{case}: hidden rel-L2 {hidden:.2e}, pooled {pooled:.2e}");
            assert!(hidden < 2e-3 && pooled < 2e-3, "{case}");
        }
    }
}
