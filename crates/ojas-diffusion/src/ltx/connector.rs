//! The text connectors: a small gated transformer over the text features, with the sequence
//! padded to at least 1024 positions by learnable registers.

use anyhow::{ensure, Result};
use ojas_formats::gguf::Gguf;

use super::block::{Attn, Ff};
use super::ops::rms_row;
use super::rope::{self, RopeTable, Pos};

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

/// The sequence a connector reads: the text, then the learnt registers tiled out to at least 1024 positions and to a
/// whole number of tilings (a text of 2341 rows with 128 registers is read as 2432), each position taking its own.
pub fn padded(text: &[f32], registers: &[f32], d: usize) -> Vec<f32> {
    let (n, regs) = (text.len() / d, registers.len() / d);
    let mut x = text.to_vec();
    for i in n..MIN_LEN.max(n).div_ceil(regs) * regs {
        let r = i % regs;
        x.extend_from_slice(&registers[r * d..(r + 1) * d]);
    }
    x
}

/// The 1-D rotary table over `len` positions of a `d`-wide connector.
pub fn positions_table(len: usize, theta: f64, d: usize) -> Result<RopeTable> {
    let positions: Vec<Pos> = (0..len).map(|i| vec![(i as f32, i as f32)]).collect();
    rope::table(&positions, &[MAX_POS], theta, d, false)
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

    /// `text` is `[tokens][width]`; the result has as many rows as [`padded`] makes (1024 for up to 1024 tokens).
    pub fn forward(&self, text: &[f32]) -> Result<Vec<f32>> {
        let d = self.width;
        let n = text.len() / d;
        let mut x = padded(text, &self.registers, d);
        let pe = positions_table(x.len() / d, self.theta, d)?;
        debug_assert!(x.len() / d >= MIN_LEN.max(n));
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
