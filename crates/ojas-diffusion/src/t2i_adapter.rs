//! The T2I-Adapter of the reference pipeline's the reference implementation (`Adapter`, the SDXL and SD 1.5 layout with residual blocks): a
//! picture hint is pixel-unshuffled, passed through a convolution and four stages of residual blocks, and each stage's feature
//! goes to the UNet's matching input block. Weights are read under the reference pipeline's names (`conv_in`, `body.N.*`) or the reference library's
//! (`adapter.conv_in`, `adapter.body.I.resnets.J.*`; not run against a released the reference library file here).
//! The light variant (`Adapter_light`) is not read.

use anyhow::{bail, ensure, Context, Result};
use ojas_cpu::cpu_cnn::{conv2d, Act, ConvShape};
use ojas_formats::safetensors::SafeIndex;

/// A feature map `[channels][height][width]`.
pub type Feature = (Vec<f32>, [usize; 3]);

/// What the UNet takes: one feature (or none) for each of its input blocks, and the middle block's.
pub struct Features {
    pub input: Vec<Option<Feature>>,
    pub middle: Vec<Feature>,
}

struct Conv {
    w: Vec<f32>,
    b: Vec<f32>,
    cin: usize,
    cout: usize,
    k: usize,
}

struct Block {
    in_conv: Option<Conv>,
    block1: Conv,
    block2: Conv,
    skep: Option<Conv>,
    /// A strided convolution of the block's input width (`use_conv`) or an average pool.
    down: Option<Option<Conv>>,
}

pub struct Adapter {
    unshuffle: usize,
    conv_in: Conv,
    blocks: Vec<Block>,
    stages: usize,
    per_stage: usize,
    /// SDXL's layout (unshuffle 16, the second stage keeps the size, the third halves it).
    xl: bool,
}

fn get(ix: &SafeIndex, names: &[String]) -> Result<Vec<f32>> {
    for n in names {
        if ix.contains(n) {
            return ix.read_f32(n);
        }
    }
    bail!("none of {names:?} in the file")
}

fn find<'a>(ix: &SafeIndex, names: &'a [String]) -> Option<&'a str> {
    names.iter().find(|n| ix.contains(n)).map(|n| n.as_str())
}

impl Adapter {
    pub fn load(ix: &SafeIndex) -> Result<Adapter> {
        let conv_names = |stem: &str, ext: &str| vec![format!("{stem}.{ext}"), format!("adapter.{stem}.{ext}")];
        let body_names = |n: usize, stem: &str, ext: &str| {
            vec![format!("body.{n}.{stem}.{ext}"), format!("adapter.body.{}.resnets.{}.{stem}.{ext}", n / 2, n % 2), format!("adapter.body.{}.{stem}.{ext}", n / 2)]
        };
        let load = |names_w: Vec<String>, names_b: Vec<String>| -> Result<Conv> {
            let name = find(ix, &names_w).with_context(|| format!("none of {names_w:?}"))?.to_string();
            let s = ix.shape(&name)?.to_vec();
            ensure!(s.len() == 4 && s[2] == s[3], "{name} is {s:?}");
            Ok(Conv { w: ix.read_f32(&name)?, b: get(ix, &names_b)?, cin: s[1], cout: s[0], k: s[2] })
        };
        let conv_in = load(conv_names("conv_in", "weight"), conv_names("conv_in", "bias"))?;
        let cin = conv_in.cin;
        ensure!(cin == 256 * 3 || cin == 256 || cin == 64 * 3 || cin == 64 || cin == 768 || cin == 192, "conv_in takes {cin} channels");
        let xl = cin == 256 || cin == 768;
        let unshuffle = if xl { 16 } else { 8 };
        ensure!(cin % (unshuffle * unshuffle) == 0, "conv_in takes {cin} channels for an unshuffle of {unshuffle}");
        let (n_blocks, mut blocks) = ((0..).take_while(|&n| find(ix, &body_names(n, "block1", "weight")).is_some()).count(), Vec::new());
        let stages = 4;
        ensure!(n_blocks > 0 && n_blocks % stages == 0, "{n_blocks} residual blocks");
        let per_stage = n_blocks / stages;
        let (no_down, down): (Vec<usize>, Vec<usize>) = if xl { (vec![1], vec![2]) } else { (vec![], vec![3, 2, 1]) };
        for n in 0..n_blocks {
            let (i, j) = (n / per_stage, n % per_stage);
            let opt = |stem: &str| -> Result<Option<Conv>> {
                let w = body_names(n, stem, "weight");
                if find(ix, &w).is_none() {
                    return Ok(None);
                }
                load(w, body_names(n, stem, "bias")).map(Some)
            };
            let is_down = down.contains(&i) && j == 0;
            let _ = &no_down;
            blocks.push(Block {
                in_conv: opt("in_conv")?,
                block1: load(body_names(n, "block1", "weight"), body_names(n, "block1", "bias"))?,
                block2: load(body_names(n, "block2", "weight"), body_names(n, "block2", "bias"))?,
                skep: opt("skep")?,
                down: if is_down { Some(opt("down_opt.op")?) } else { None },
            });
        }
        Ok(Adapter { unshuffle, conv_in, blocks, stages, per_stage, xl })
    }

    /// The side a hint must be a multiple of.
    pub fn unshuffle_amount(&self) -> usize {
        self.unshuffle
    }

    /// The features of a picture hint `[3][height][width]` in `[0, 1]`... as the reference pipeline hands it (the sides multiples of the unshuffle).
    pub fn features(&self, hint: &[f32], channels: usize, height: usize, width: usize) -> Result<Features> {
        let r = self.unshuffle;
        ensure!(height % r == 0 && width % r == 0 && hint.len() == channels * height * width, "a hint of {} values is not {channels}x{height}x{width} with sides of {r}s", hint.len());
        ensure!(channels * r * r == self.conv_in.cin, "{channels} hint channels unshuffled by {r} give {}, conv_in takes {}", channels * r * r, self.conv_in.cin);
        let (h, w) = (height / r, width / r);
        let mut x = vec![0.0; channels * r * r * h * w];
        for c in 0..channels {
            for i in 0..r {
                for j in 0..r {
                    let o = (c * r * r + i * r + j) * h * w;
                    for y in 0..h {
                        for xx in 0..w {
                            x[o + y * w + xx] = hint[(c * height + y * r + i) * width + xx * r + j];
                        }
                    }
                }
            }
        }
        let conv = |c: &Conv, x: &[f32], h: usize, w: usize, stride: usize, act: Act| -> (Vec<f32>, usize, usize) {
            let pad = c.k / 2;
            let s = ConvShape { n: 1, cin: c.cin, h, w, cout: c.cout, kh: c.k, kw: c.k, group: 1, stride: [stride; 2], pads: [pad; 4], dilation: [1; 2] };
            let (oh, ow) = s.out_hw();
            let mut out = vec![0.0; c.cout * oh * ow];
            conv2d(x, &c.w, Some(&c.b), &s, act, 2, &mut out);
            (out, oh, ow)
        };
        let (mut x, mut h, mut w) = conv(&self.conv_in, &x, h, w, 1, Act::None);
        let mut feats: Vec<Option<Feature>> = Vec::new();
        for i in 0..self.stages {
            for j in 0..self.per_stage {
                let b = &self.blocks[i * self.per_stage + j];
                if let Some(d) = &b.down {
                    match d {
                        Some(c) => (x, h, w) = conv(c, &x, h, w, 2, Act::None),
                        None => {
                            ensure!(h % 2 == 0 && w % 2 == 0, "an average-pool downsample of {h}x{w}");
                            let ch = x.len() / (h * w);
                            let (oh, ow) = (h / 2, w / 2);
                            let mut y = vec![0.0; ch * oh * ow];
                            for c in 0..ch {
                                for p in 0..oh {
                                    for q in 0..ow {
                                        let at = |dy: usize, dx: usize| x[(c * h + 2 * p + dy) * w + 2 * q + dx];
                                        y[(c * oh + p) * ow + q] = (at(0, 0) + at(0, 1) + at(1, 0) + at(1, 1)) / 4.0;
                                    }
                                }
                            }
                            (x, h, w) = (y, oh, ow);
                        }
                    }
                }
                if let Some(c) = &b.in_conv {
                    (x, h, w) = conv(c, &x, h, w, 1, Act::None);
                }
                let (hid, ..) = conv(&b.block1, &x, h, w, 1, Act::Relu);
                let (mut out, ..) = conv(&b.block2, &hid, h, w, 1, Act::None);
                let skip = match &b.skep {
                    Some(c) => conv(c, &x, h, w, 1, Act::None).0,
                    None => x.clone(),
                };
                out.iter_mut().zip(skip).for_each(|(a, b)| *a += b);
                x = out;
            }
            if self.xl {
                feats.push(None);
                if i == 0 {
                    feats.push(None);
                    feats.push(None);
                }
                if i == 2 {
                    feats.push(None);
                }
            } else {
                feats.push(None);
                feats.push(None);
            }
            feats.push(Some((x.clone(), [x.len() / (h * w), h, w])));
        }
        feats.reverse();
        if self.xl {
            let middle = feats.remove(0).into_iter().collect();
            Ok(Features { input: feats, middle })
        } else {
            Ok(Features { input: feats, middle: vec![] })
        }
    }
}
