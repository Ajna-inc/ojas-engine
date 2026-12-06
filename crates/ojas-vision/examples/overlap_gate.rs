//! A model's recorded forward pass on the GPU, for telling two ways of running it apart: the
//! outputs for a few inputs go to a file, to compare byte for byte between runs; every later
//! forward must reproduce them; and the device forward is timed.
//!
//! `overlap_gate <model.onnx> <batch> <rounds> <outputs file> [width]`
//!
//! The activations are in a shared arena, as the pipelines plan them. Runs that are compared
//! must use the same convolution variants: either `OJAS_AUTOTUNE=0` for all, or
//! `OJAS_GATE_PICKS=<file>`. If the file does not exist, the run tunes as usual and writes
//! what it picked there; if it does, those picks are used and nothing is tuned.
//! `OJAS_CONV_SPEC=1` specialises the convs for whichever variants they then have.
//! `OJAS_GATE_UNTIMED=1` compares bytes only.

use std::collections::HashMap;
use std::time::Instant;

use anyhow::{ensure, Result};
use ojas_vision::exec_gpu::{ArenaOf, GpuExecutor};

const INPUTS: u64 = 4;

fn input(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 40) as f32 / (1u64 << 24) as f32
        })
        .collect()
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() >= 5, "overlap_gate <model.onnx> <batch> <rounds> <outputs file> [width]");
    let model = ojas_formats::onnx::load(&a[1])?;
    let (batch, rounds): (usize, usize) = (a[2].parse()?, a[3].parse()?);
    let mut binds = HashMap::from([("batch".to_string(), batch)]);
    if let Some(w) = a.get(5) {
        for vi in &model.graph.inputs {
            if let Some(ojas_formats::onnx::OnnxDim::Param(p)) = vi.dims.get(3) {
                binds.insert(p.clone(), w.parse()?);
            }
        }
    }
    let mut g = ojas_vision::import(&model, &binds)?;
    ojas_vision::passes::optimize(&mut g);
    ojas_vision::passes::lower_for_gpu(&mut g);
    let numel = g.tensors[g.inputs[0]].numel();
    let picks_file = std::env::var("OJAS_GATE_PICKS").ok().map(std::path::PathBuf::from);
    let picks = picks_file.as_ref().filter(|f| f.exists()).map(std::fs::read_to_string).transpose()?;
    let spec = std::env::var("OJAS_CONV_SPEC").is_ok_and(|v| v == "1");
    let started = Instant::now();
    let arena = ArenaOf::<ojas_cuda::CudaGpu>::new();
    let mut ex = GpuExecutor::<ojas_cuda::CudaGpu>::new_in(&g, 0, Some(&arena))?;
    if let Some(p) = &picks {
        ex.set_conv_variants(&p.lines().map(String::from).collect::<Vec<_>>())?;
    }
    // tunes, or compiles the specialised convs, as the settings ask
    ex.run(&input(numel, 0))?;
    println!("planned and first forward in {:.1} s", started.elapsed().as_secs_f64());
    let used = ex.conv_variants();
    match (&picks_file, &picks) {
        (Some(f), None) => {
            std::fs::write(f, used.iter().map(|v| format!("{v}\n")).collect::<String>())?;
            println!("wrote the picks of {} convs to {}", used.len(), f.display());
        }
        (Some(f), Some(_)) => println!("used the picks of {} convs from {}", used.len(), f.display()),
        (None, _) => {}
    }
    if spec {
        // compiled by now: this only counts them
        println!("{} convs specialised", ex.set_specialized(true)?);
    }

    let mut run = |seed: u64| -> Result<Vec<u8>> {
        let outputs = ex.run(&input(numel, seed))?;
        Ok(outputs.iter().flatten().flat_map(|v| v.to_bits().to_le_bytes()).collect())
    };
    let first: Vec<Vec<u8>> = (0..INPUTS).map(&mut run).collect::<Result<_>>()?;
    std::fs::write(&a[4], first.concat())?;
    println!("wrote {} bytes of outputs for {INPUTS} inputs to {}", first.concat().len(), a[4]);
    for round in 0..rounds {
        let seed = (round as u64 * 7 + 1) % INPUTS;
        ensure!(run(seed)? == first[seed as usize], "round {round}: input {seed} gave other outputs than the first time");
    }
    println!("{rounds} further forwards gave the same bytes");
    // on a card that is also doing other work a time means nothing
    if std::env::var("OJAS_GATE_UNTIMED").is_ok_and(|v| v == "1") {
        return Ok(());
    }

    let mut times = Vec::with_capacity(200);
    // up to working clocks: nothing may have been tuned, which would have done it
    let warm = Instant::now();
    while warm.elapsed().as_millis() < 500 {
        ex.forward_device()?;
    }
    for _ in 0..200 {
        let t = Instant::now();
        ex.forward_device()?;
        times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(f64::total_cmp);
    println!("batch {batch}: device forward median {:.3} ms, min {:.3} ms", times[100], times[0]);
    Ok(())
}
