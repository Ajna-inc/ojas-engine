//! The text connectors: a small gated transformer over the text features, with the sequence
//! padded to at least 1024 positions by learnable registers.

use anyhow::{ensure, Result};
use ojas_formats::gguf::Gguf;

use super::block::{Attn, Ff};
use super::ops::rms_row;
use super::rope::{self, Pos};

const MIN_LEN: usize = 1024;
const MAX_POS: f64 = 4096.0;

pub struct Connector {
    blocks: Vec<(Attn, Ff)>,
    registers: Vec<f32>,
    width: usize,
    theta: f64,
    norm_eps: f32,
    qk_eps: f32,
}

fn rms(x: &[f32], d: usize, eps: f32) -> Vec<f32> {
    let mut o = vec![0.0; x.len()];
    for (a, b) in x.chunks_exact(d).zip(o.chunks_exact_mut(d)) {
        rms_row(a, eps, b);
    }
    o
}

impl Connector {
    #[allow(clippy::too_many_arguments)]
    pub fn load(g: &mut Gguf, p: &str, layers: usize, heads: usize, head_dim: usize, theta: f64, norm_eps: f32, qk_eps: f32) -> Result<Self> {
        let width = heads * head_dim;
        let mut blocks = Vec::with_capacity(layers);
        for i in 0..layers {
            let b = format!("{p}.transformer_1d_blocks.{i}");
            blocks.push((Attn::load(g, &format!("{b}.attn1"), heads, head_dim)?, Ff::load(g, &format!("{b}.ff"))?));
        }
        let registers = g.read_f32(&format!("{p}.learnable_registers"))?;
        ensure!(registers.len() % width == 0 && !registers.is_empty(), "registers do not have width {width}");
        Ok(Connector { blocks, registers, width, theta, norm_eps, qk_eps })
    }

    /// `text` is `[tokens][width]`; the result is `[max(1024, tokens)][width]`.
    pub fn forward(&self, text: &[f32]) -> Result<Vec<f32>> {
        let d = self.width;
        let n = text.len() / d;
        let regs = self.registers.len() / d;
        let len = MIN_LEN.max(n);
        let mut x = text.to_vec();
        // the registers are tiled to cover the length; positions past the text take theirs
        for i in n..len {
            let r = i % regs;
            x.extend_from_slice(&self.registers[r * d..(r + 1) * d]);
        }
        let positions: Vec<Pos> = (0..len).map(|i| vec![(i as f32, i as f32)]).collect();
        let pe = rope::table(&positions, &[MAX_POS], self.theta, d, false)?;
        for (attn, ff) in &self.blocks {
            let h = rms(&x, d, self.norm_eps);
            let o = attn.forward(&h, &h, Some(&pe), Some(&pe), self.qk_eps);
            x.iter_mut().zip(&o).for_each(|(a, b)| *a += b);
            let o = ff.forward(&rms(&x, d, self.norm_eps));
            x.iter_mut().zip(&o).for_each(|(a, b)| *a += b);
        }
        Ok(rms(&x, d, self.norm_eps))
    }
}
