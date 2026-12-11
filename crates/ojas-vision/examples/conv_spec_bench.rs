//! Generic against per-conv compiled geometry (`GpuExecutor::set_specialized`) on one
//! executor, so the tuned conv variants are the same for both: outputs compared bit for bit,
//! device forwards timed, the two alternating. Runs the GPU.
//! `conv_spec_bench model.onnx [batch] [iterations] [rounds]`
use anyhow::{ensure, Result};
use ojas_vision::exec_gpu::GpuExecutor;
use std::collections::HashMap;
use std::time::Instant;

fn median_ms(ex: &mut GpuExecutor<ojas_cuda::CudaGpu>, n: usize) -> Result<f64> {
    for _ in 0..10 {
        ex.forward_device()?;
    }
    let mut t = Vec::with_capacity(n);
    for _ in 0..n {
        let now = Instant::now();
        ex.forward_device()?;
        t.push(now.elapsed().as_secs_f64() * 1e3);
    }
    t.sort_by(f64::total_cmp);
    Ok(t[n / 2])
}

fn bits(o: &[Vec<f32>]) -> Vec<u32> {
    o.iter().flatten().map(|v| v.to_bits()).collect()
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() > 1, "conv_spec_bench model.onnx [batch] [iterations] [rounds]");
    let arg = |i: usize, d: usize| a.get(i).and_then(|v| v.parse().ok()).unwrap_or(d);
    let (batch, iterations, rounds) = (arg(2, 1), arg(3, 200).max(1), arg(4, 3).max(1));
    ensure!(std::env::var_os("OJAS_CONV_SPEC").is_none(), "unset OJAS_CONV_SPEC: this compares both");
    let model = ojas_formats::onnx::load(&a[1])?;
    let mut graph = ojas_vision::import(&model, &HashMap::from([("batch".into(), batch)]))?;
    ojas_vision::passes::optimize(&mut graph);
    ojas_vision::passes::lower_for_gpu(&mut graph);
    let numel: usize = graph.shape(graph.inputs[0]).iter().product();
    let mut state = 0x2545_f491u32;
    let input: Vec<f32> = (0..numel)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 8) as f32 / (1u32 << 24) as f32
        })
        .collect();
    let mut ex = GpuExecutor::<ojas_cuda::CudaGpu>::new(&graph, 0)?;
    let reference = bits(&ex.run(&input)?);
    ensure!(bits(&ex.run(&input)?) == reference, "the generic kernels do not repeat their own output");
    let t = Instant::now();
    let n = ex.set_specialized(true)?;
    let compile = t.elapsed().as_secs_f64();
    let mut differing = 0;
    println!("{} batch {batch}: {n} convs specialised, compiled in {compile:.1} s", a[1].rsplit('/').next().unwrap_or(""));
    println!("| round | generic ms | specialised ms | ratio |\n|---:|---:|---:|---:|");
    for round in 0..rounds {
        let mut ms = [0.0; 2];
        // the order swaps each round, so that drift in clocks falls on both
        for k in 0..2 {
            let on = (k + round) % 2 == 1;
            ex.set_specialized(on)?;
            differing += bits(&ex.run(&input)?).iter().zip(&reference).filter(|(x, y)| x != y).count();
            ms[on as usize] = median_ms(&mut ex, iterations)?;
        }
        println!("| {round} | {:.4} | {:.4} | {:.3} |", ms[0], ms[1], ms[0] / ms[1]);
    }
    println!("output values differing from the generic run: {differing} of {} per run", reference.len());
    ensure!(differing == 0, "outputs differ");
    Ok(())
}
