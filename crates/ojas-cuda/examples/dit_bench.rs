//! Seconds a step of a picture or video transformer takes through the public `Dit` path (what
//! the reference pipeline nodes call), with a random latent and caption.
//!
//! ```sh
//! dit_bench <zimage|flux2|krea2|qwen_image21|wan> <file> <latent height> <latent width> [--frames N]
//!     [--words N] [--steps N] [--sigma S] [--save FILE | --compare FILE]
//! ```
//!
//! Prints the first step (kernels, caption), then the median and the minimum of the others, and
//! a checksum of the last output so two builds can be compared. `OJAS_CUDA_PROFILE=1` adds the
//! per-kernel table. `--save` writes the last output (raw f32), `--compare` prints its relative
//! L2 distance from one saved by another build or setting.

use std::time::Instant;

use anyhow::{bail, Context, Result};
use ojas_cuda::dit::{Dit, Info, Kind, StepIn};
use ojas_cuda::CudaGpu;

fn main() -> Result<()> {
    let mut plain = Vec::new();
    let (mut frames, mut words, mut steps, mut sigma) = (1usize, 512usize, 6usize, 0.7f32);
    let (mut save, mut compare) = (None, None);
    let mut rest = std::env::args().skip(1);
    while let Some(a) = rest.next() {
        let mut value = |name: &str| rest.next().with_context(|| format!("--{name} needs a value"));
        match a.as_str() {
            "--frames" => frames = value("frames")?.parse()?,
            "--words" => words = value("words")?.parse()?,
            "--steps" => steps = value("steps")?.parse()?,
            "--sigma" => sigma = value("sigma")?.parse()?,
            "--save" => save = Some(value("save")?),
            "--compare" => compare = Some(value("compare")?),
            _ => plain.push(a),
        }
    }
    let [kind, file, height, width] = &plain[..] else { bail!("dit_bench <kind> <file> <height> <width> [--frames N] [--words N] [--steps N] [--sigma S]") };
    let kind = Kind::from_name(kind).with_context(|| format!("no model kind {kind}"))?;
    let (height, width): (usize, usize) = (height.parse()?, width.parse()?);
    let info = Info::read(kind, file)?;
    let mut gpu = CudaGpu::new(0)?;
    let t = Instant::now();
    let mut dit = Dit::load(&mut gpu, &info, None)?;
    eprintln!("loaded in {:.1?}", t.elapsed());
    let latent: Vec<f32> = (0..info.channels * frames * height * width).map(|i| (i as f32 * 0.7).sin()).collect();
    let caption: Vec<f32> = (0..words * info.context).map(|i| (i as f32 * 0.3).cos() * 0.2).collect();
    let mut times = Vec::new();
    let mut last = Vec::new();
    for i in 0..steps {
        // a different noise level at each step, as a sampler has it
        let s = [sigma * (1.0 - 0.05 * i as f32)];
        let t = Instant::now();
        last = dit.step(&StepIn { latent: &latent, frames, height, width, sigmas: &s, caption: &caption, id: 1, pooled: &[], guidance: None, references: &[], controls: &[], clean: false, wan: Default::default() })?;
        let d = t.elapsed().as_secs_f64();
        eprintln!("step {i}: {d:.3} s");
        times.push(d);
    }
    let mut rest = times[1..].to_vec();
    rest.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let sum: f64 = last.iter().map(|v| *v as f64).sum();
    let norm: f64 = last.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt();
    println!("{} {}x{}x{}: first {:.3} s, median {:.3} s, min {:.3} s; out sum {sum:.6} norm {norm:.6}", kind.name(), frames, height, width, times[0], rest[rest.len() / 2], rest[0]);
    if let Some(file) = save {
        std::fs::write(&file, last.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
    }
    if let Some(file) = compare {
        let then: Vec<f32> = std::fs::read(&file)?.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        anyhow::ensure!(then.len() == last.len(), "{file} has {} values, this run {}", then.len(), last.len());
        let num: f64 = last.iter().zip(&then).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
        let den: f64 = then.iter().map(|b| (*b as f64).powi(2)).sum();
        println!("relative L2 distance from {file}: {:.3e}", (num / den).sqrt());
    }
    Ok(())
}
