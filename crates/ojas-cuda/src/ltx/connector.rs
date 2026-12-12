//! The text connectors on the device: a short 1-D transformer over the encoder's features
//! and the learnt registers, one for the video width and one for the audio width.

use anyhow::{ensure, Result};
use ojas_diffusion::ltx::connector::{padded, positions_table};
use ojas_diffusion::ltx::LtxConfig;
use ojas_formats::gguf::Gguf;

use super::LtxGpu;
use crate::CuBuf;

impl LtxGpu<'_> {
    fn unit_norm(&self, x: &CuBuf, ones: &CuBuf, d: usize, rows: usize, eps: f32) -> Result<CuBuf> {
        let out = self.alloc(rows * d)?;
        self.k("rmsnorm_m", &[(x, 0), (ones, 0), (&out, 0)], &[d as u32, eps.to_bits()], [rows as u32, 1, 1], [256, 1, 1])?;
        Ok(out)
    }

    fn connector(&self, g: &mut Gguf, c: &LtxConfig, prefix: &str, heads: usize, hd: usize, text: &[f32]) -> Result<Vec<f32>> {
        let d = heads * hd;
        let registers = g.read_f32(&format!("{prefix}.learnable_registers"))?;
        ensure!(!registers.is_empty() && registers.len() % d == 0, "{prefix}: registers do not have width {d}");
        let x = padded(text, &registers, d);
        let len = x.len() / d;
        let table = positions_table(len, c.rope_theta, d)?;
        let pe = (self.f32(&table.cos)?, self.f32(&table.sin)?);
        let ones = self.f32(&vec![1.0; d])?;
        let x = self.f32(&x)?;
        let total = len * d;
        let add = |y: &CuBuf| self.k("na_add", &[(&x, 0), (y, 0)], &[total as u32], [total.div_ceil(256) as u32, 1, 1], [256, 1, 1]);
        for i in 0..c.connector_layers {
            let b = format!("{prefix}.transformer_1d_blocks.{i}");
            let attn = self.attn(g, &format!("{b}.attn1"), heads, hd)?;
            let ff = self.ff(g, &format!("{b}.ff"))?;
            let h = self.unit_norm(&x, &ones, d, len, c.norm_eps)?;
            let o = self.attention(&attn, &h, len, &h, len, Some(&pe), Some(&pe), c.qk_norm_eps)?;
            add(&o)?;
            let h = self.unit_norm(&x, &ones, d, len, c.norm_eps)?;
            let o = self.feed_forward(&ff, &h, len)?;
            add(&o)?;
        }
        let out = self.unit_norm(&x, &ones, d, len, c.norm_eps)?;
        self.download(&out, total)
    }

    /// `ojas_diffusion::ltx::model::connect` on the device.
    pub fn connect(&self, g: &mut Gguf, c: &LtxConfig, features: &[f32]) -> Result<Vec<f32>> {
        let (vd, ad) = (c.video.width(), c.audio.width());
        ensure!(!features.is_empty() && features.len() % (vd + ad) == 0, "text features are not {}-wide", vd + ad);
        let part = |from: usize, width: usize| -> Vec<f32> { features.chunks_exact(vd + ad).flat_map(|r| r[from..from + width].iter().copied()).collect() };
        let v = self.connector(g, c, "video_embeddings_connector", 32, 128, &part(0, vd))?;
        let a = self.connector(g, c, "audio_embeddings_connector", 32, 64, &part(vd, ad))?;
        Ok(v.chunks_exact(vd).zip(a.chunks_exact(ad)).flat_map(|(x, y)| x.iter().chain(y).copied()).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CudaGpu;
    use ojas_formats::safetensors::SafeTensors;

    /// The positive prompt's features (`text1`) through both connectors against the context
    /// the reference fed its transformer.
    #[test]
    #[ignore]
    fn connectors_on_the_device_match_the_reference() {
        let (Ok(gg), Ok(dir)) = (std::env::var("OJAS_LTX_GGUF"), std::env::var("OJAS_LTX_DUMP")) else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::new(&mut gpu).unwrap();
        let mut g = Gguf::open(&gg).unwrap();
        let c = LtxConfig::from_gguf(&g).unwrap();
        let text = SafeTensors::open(&format!("{dir}/text1.safetensors")).unwrap().f32("out").unwrap();
        let want = SafeTensors::open(&format!("{dir}/dit0.in.safetensors")).unwrap().f32("context").unwrap();
        let t = std::time::Instant::now();
        let got = ltx.connect(&mut g, &c, &text).unwrap();
        let (n, d) = got.iter().zip(&want).fold((0.0f64, 0.0f64), |(n, d), (a, b)| (n + ((a - b) as f64).powi(2), d + (*b as f64).powi(2)));
        let e = (n / d).sqrt();
        eprintln!("connectors: rel-L2 {e:.5} in {:.2?}", t.elapsed());
        assert!(got.len() == want.len() && e < 0.02, "{e}");
    }
}
