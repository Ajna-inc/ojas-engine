//! A backend that computes nothing and counts the bytes `ojas_cuda::vae` would hold: what a
//! picture or clip of a size needs, without a device. Volumes are laid out as there (f16,
//! channels to a multiple of 8, the borders the next convolution reads).

use std::cell::Cell;
use std::rc::Rc;

use anyhow::{ensure, Result};

use super::{Backend, ConvDef, NormDef, Shape};

/// Bytes alive now and at most.
#[derive(Default)]
pub struct Count {
    now: Cell<u64>,
    most: Cell<u64>,
}

#[derive(Default)]
pub struct Meter(Rc<Count>);

/// A buffer that is counted until it is dropped.
pub struct Held(Rc<Count>, u64);

impl Drop for Held {
    fn drop(&mut self) {
        self.0.now.set(self.0.now.get() - self.1);
    }
}

pub struct Volume {
    _bytes: Held,
    shape: Shape,
    /// Rows and columns, and frames in front, of zeros around it.
    border: (usize, usize),
}

pub struct Conv {
    _bytes: Held,
    out: usize,
    kernel: [usize; 2],
    stride: usize,
    stride_t: usize,
}

impl Conv {
    fn border(&self) -> (usize, usize) {
        (if self.kernel[1] == 1 { 0 } else { 3 - self.stride.min(2) }, if self.stride_t == 1 { self.kernel[0] - 1 } else { 0 })
    }
}

impl Meter {
    pub fn now(&self) -> u64 {
        self.0.now.get()
    }

    pub fn most(&self) -> u64 {
        self.0.most.get()
    }

    fn hold(&self, bytes: usize) -> Held {
        let now = self.now() + bytes as u64;
        self.0.now.set(now);
        self.0.most.set(self.most().max(now));
        Held(self.0.clone(), bytes as u64)
    }

    fn volume(&self, shape: Shape, border: (usize, usize)) -> Volume {
        let c = shape.c.next_multiple_of(8);
        let bytes = (shape.t + border.1) * (shape.h + border.0) * (shape.w + border.0) * c * 2;
        Volume { _bytes: self.hold(bytes), shape, border }
    }
}

impl Backend for Meter {
    type T = Volume;
    type Conv = Conv;
    type Norm = ();

    fn conv_def(&self, def: ConvDef) -> Result<Conv> {
        let [out, cin, kt, kh, kw] = def.dims;
        let row = (kt * kh * kw * cin.next_multiple_of(8)).next_multiple_of(32);
        Ok(Conv { _bytes: self.hold(out.next_multiple_of(128) * (row + 1) * 2), out, kernel: [kt, kh], stride: def.stride, stride_t: def.stride_t })
    }

    fn norm_def(&self, _: NormDef) -> Result<()> {
        Ok(())
    }

    fn upload(&self, _: &[f32], shape: Shape) -> Result<Volume> {
        Ok(self.volume(shape, (0, 0)))
    }

    /// Nothing is computed, so there are no values to give.
    fn download(&self, x: &Volume) -> Result<Vec<f32>> {
        let _packed = (x.border != (0, 0)).then(|| self.volume(x.shape, (0, 0)));
        Ok(vec![])
    }

    fn shape(&self, x: &Volume) -> Shape {
        x.shape
    }

    fn conv(&self, x: &Volume, conv: &Conv, history: Option<&mut Option<Volume>>) -> Result<Volume> {
        let (s, need) = (x.shape, conv.border());
        let _moved = (x.border.0 < need.0 || x.border.1 < need.1).then(|| self.volume(s, need));
        if let (Some(history), true) = (history, need.1 > 0) {
            *history = Some(self.volume(Shape { t: need.1, ..s }, (0, 0)));
        }
        let side = |n: usize| (n + need.0 - conv.kernel[1]) / conv.stride + 1;
        ensure!(s.t + need.1 >= conv.kernel[0], "{} frames for a kernel of {}", s.t, conv.kernel[0]);
        let shape = Shape::new((s.t + need.1 - conv.kernel[0]) / conv.stride_t + 1, side(s.h), side(s.w), conv.out);
        let out = self.volume(shape, (0, 0));
        // where each pixel's patch and output are
        let _offsets = self.hold(2 * 4 * shape.t * shape.h * shape.w);
        Ok(out)
    }

    fn norm(&self, x: &Volume, _: &(), _: bool, next: Option<&Conv>) -> Result<Volume> {
        Ok(self.volume(x.shape, next.map_or((0, 0), Conv::border)))
    }

    fn add(&self, a: Volume, _: &Volume) -> Result<Volume> {
        Ok(a)
    }

    fn upsample(&self, x: &Volume, next: Option<&Conv>) -> Result<Volume> {
        let s = x.shape;
        Ok(self.volume(Shape { h: 2 * s.h, w: 2 * s.w, ..s }, next.map_or((0, 0), Conv::border)))
    }

    fn attention(&self, q: &Volume, _: &Volume, _: &Volume) -> Result<Volume> {
        let s = q.shape;
        let out = self.volume(s, (0, 0));
        let (n, m) = ((s.h * s.w).next_multiple_of(32), (s.h * s.w).min(1024));
        // keys, values, and a run of queries' scores as f32 and f16
        let _run = self.hold(2 * n * s.c * 2 + m * n * 6 + m * s.c * 2);
        Ok(out)
    }

    fn split_frames(&self, x: &Volume) -> Result<Volume> {
        Ok(self.volume(Shape { t: 2 * x.shape.t, c: x.shape.c / 2, ..x.shape }, (0, 0)))
    }

    fn frames(&self, x: &Volume, _: usize, count: usize) -> Result<Volume> {
        Ok(self.volume(Shape { t: count, ..x.shape }, (0, 0)))
    }

    fn concat_frames(&self, a: &Volume, b: &Volume) -> Result<Volume> {
        Ok(self.volume(Shape { t: a.shape.t + b.shape.t, ..a.shape }, (0, 0)))
    }

    fn dup_up(&self, x: &Volume, c: usize, ft: usize, fs: usize, skip: usize) -> Result<Volume> {
        let s = x.shape;
        Ok(self.volume(Shape::new(ft * s.t - skip, fs * s.h, fs * s.w, c), (0, 0)))
    }

    fn avg_down(&self, x: &Volume, c: usize, ft: usize, fs: usize) -> Result<Volume> {
        let s = x.shape;
        Ok(self.volume(Shape::new(s.t.div_ceil(ft), s.h / fs, s.w / fs, c), (0, 0)))
    }
}

#[cfg(test)]
mod tests {
    use super::super::Vae;
    use super::*;

    #[test]
    fn buffers_count_until_they_are_dropped() {
        let m = Meter::default();
        let a = m.volume(Shape::new(1, 4, 4, 3), (0, 0));
        assert_eq!(m.now(), 4 * 4 * 8 * 2);
        drop(m.volume(Shape::new(1, 2, 2, 8), (2, 2)));
        assert_eq!((m.now(), m.most()), (256, 256 + 3 * 4 * 4 * 16));
        drop(a);
        assert_eq!(m.now(), 0);
    }

    /// Device memory for an autoencoder's clips, from its layers' shapes:
    /// `OJAS_VAE_FILE=<file> cargo test -p ojas-diffusion -- --ignored vae_memory --nocapture`
    #[test]
    #[ignore = "needs an autoencoder's file (OJAS_VAE_FILE); the values of its weights do not matter"]
    fn vae_memory_of_clips() {
        let m = Meter::default();
        let vae = Vae::load(&m, &std::env::var("OJAS_VAE_FILE").expect("OJAS_VAE_FILE"), true, false).unwrap();
        let d = vae.decoder.as_ref().unwrap();
        println!("weights {:.2} GB", m.now() as f64 / 1e9);
        for (width, height) in [(832, 480), (1280, 720)] {
            m.0.most.set(m.now());
            let shape = Shape::new(1, height / vae.scale, width / vae.scale, vae.z);
            let mut state = d.state();
            // the first latent frame, the second, whose convolutions have a past, and one like all later ones
            for _ in 0..3 {
                let x = m.upload(&[], shape).unwrap();
                let x = match &vae.pre {
                    Some(c) => m.conv(&x, c, None).unwrap(),
                    None => x,
                };
                let y = d.chunk(&m, x, &mut state).unwrap();
                assert_eq!((y.shape.h * vae.patch, y.shape.w * vae.patch), (height, width));
            }
            println!("{width}x{height}: at most {:.2} GB, of which {:.2} carried between latent frames", m.most() as f64 / 1e9, m.now() as f64 / 1e9);
        }
    }
}
