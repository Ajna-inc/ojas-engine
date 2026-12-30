//! The noise a seed gives. ComfyUI draws the initial noise on the CPU with PyTorch's Mersenne
//! Twister and its Box-Muller fill, so the same seed gives the same picture only if the draw is
//! the same. This is that draw, written from its published algorithm (MT19937, 24-bit uniform
//! floats, Box-Muller in blocks of 16) and checked against recorded values in the tests.

pub struct Mt19937 {
    state: [u32; 624],
    index: usize,
}

impl Mt19937 {
    pub fn new(seed: u64) -> Mt19937 {
        let mut state = [0u32; 624];
        state[0] = seed as u32;
        for i in 1..624 {
            state[i] = 1812433253u32.wrapping_mul(state[i - 1] ^ (state[i - 1] >> 30)).wrapping_add(i as u32);
        }
        Mt19937 { state, index: 624 }
    }

    pub fn next_u32(&mut self) -> u32 {
        if self.index >= 624 {
            for i in 0..624 {
                let y = (self.state[i] & 0x8000_0000) | (self.state[(i + 1) % 624] & 0x7fff_ffff);
                let mut v = self.state[(i + 397) % 624] ^ (y >> 1);
                if y & 1 != 0 {
                    v ^= 0x9908_b0df;
                }
                self.state[i] = v;
            }
            self.index = 0;
        }
        let mut y = self.state[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// A float in [0, 1) from the low 24 bits of one draw.
    fn uniform(&mut self) -> f32 {
        (self.next_u32() & ((1 << 24) - 1)) as f32 * (1.0 / 16_777_216.0)
    }
}

fn fill16(d: &mut [f32]) {
    for j in 0..8 {
        let u1 = 1.0 - d[j];
        let u2 = d[j + 8];
        let radius = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f32::consts::PI * u2;
        d[j] = radius * theta.cos();
        d[j + 8] = radius * theta.sin();
    }
}

/// `n` standard normal values for `seed`, as `torch.randn(n, generator=seed)` on the CPU gives.
pub fn randn(seed: u64, n: usize) -> Vec<f32> {
    let mut g = Mt19937::new(seed);
    let mut out = vec![0f32; n];
    if n < 16 {
        // small tensors use the scalar path: pairs from a double-precision Box-Muller
        let mut i = 0;
        let mut cache: Option<f64> = None;
        while i < n {
            if let Some(c) = cache.take() {
                out[i] = c as f32;
            } else {
                let hi = (g.next_u32() as u64) << 32 | g.next_u32() as u64;
                let u1 = ((hi & ((1u64 << 53) - 1)) as f64) * (1.0 / 9_007_199_254_740_992.0);
                let hi = (g.next_u32() as u64) << 32 | g.next_u32() as u64;
                let u2 = ((hi & ((1u64 << 53) - 1)) as f64) * (1.0 / 9_007_199_254_740_992.0);
                let r = (-2.0 * (1.0 - u2).ln()).sqrt();
                let t = 2.0 * std::f64::consts::PI * u1;
                out[i] = (r * t.cos()) as f32;
                cache = Some(r * t.sin());
            }
            i += 1;
        }
        return out;
    }
    for v in out.iter_mut() {
        *v = g.uniform();
    }
    let mut i = 0;
    while i + 16 <= n {
        fill16(&mut out[i..i + 16]);
        i += 16;
    }
    if n % 16 != 0 {
        let tail = &mut out[n - 16..];
        for v in tail.iter_mut() {
            *v = g.uniform();
        }
        fill16(tail);
    }
    out
}
