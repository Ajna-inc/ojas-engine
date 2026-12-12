//! Timestep conditioning: a sinusoidal embedding of the (scaled) noise level through two
//! linear layers, then a projection to `n` modulation vectors of the stream width.

use anyhow::Result;
use ojas_formats::gguf::Gguf;

use super::block::Lin;

/// Sinusoidal embedding, cosine half first, no frequency shift (period 10000).
pub fn timestep_embedding(t: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let step = -(10000.0f32).ln() / half as f32;
    let angle = |i: usize| t * (step * i as f32).exp();
    (0..half).map(|i| angle(i).cos()).chain((0..half).map(|i| angle(i).sin())).collect()
}

pub struct AdaSingle {
    l1: Lin,
    l2: Lin,
    out: Lin,
}

impl AdaSingle {
    pub fn load(g: &mut Gguf, p: &str) -> Result<Self> {
        Ok(AdaSingle {
            l1: Lin::load(g, &format!("{p}.emb.timestep_embedder.linear_1"))?,
            l2: Lin::load(g, &format!("{p}.emb.timestep_embedder.linear_2"))?,
            out: Lin::load(g, &format!("{p}.linear"))?,
        })
    }

    /// `(modulation, embedded)`: `linear(silu(e))` and `e` itself.
    pub fn forward(&self, t: f32) -> (Vec<f32>, Vec<f32>) {
        let mut h = self.l1.apply(&timestep_embedding(t, self.l1.k));
        silu(&mut h);
        let e = self.l2.apply(&h);
        let mut se = e.clone();
        silu(&mut se);
        (self.out.apply(&se), e)
    }
}

fn silu(x: &mut [f32]) {
    for v in x {
        *v /= 1.0 + (-*v).exp();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_time_is_ones_then_zeros() {
        let e = timestep_embedding(0.0, 8);
        assert_eq!(e, [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
    }
}
