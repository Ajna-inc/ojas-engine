//! Do a model's outputs stay the same, bit for bit, with a fusion turned off and on? Both
//! plans run on the same random inputs.
//!
//! `fuse_gate <model.onnx> <batch> <ENV_SWITCH>`

use anyhow::{ensure, Result};
use ojas_vision::exec_gpu::GpuExecutor;
use std::collections::HashMap;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() == 4, "usage: fuse_gate <model.onnx> <batch> <ENV_SWITCH>");
    let model = ojas_formats::onnx::parse(&std::fs::read(&a[1])?)?;
    let binds = HashMap::from([("batch".to_string(), a[2].parse()?)]);
    let mut g = ojas_vision::import(&model, &binds)?;
    ojas_vision::passes::optimize(&mut g);
    let numel = g.tensors[g.inputs[0]].numel();
    std::env::set_var(&a[3], "0");
    let mut before = GpuExecutor::<ojas_cuda::CudaGpu>::new(&g, 0)?;
    std::env::set_var(&a[3], "1");
    let mut after = GpuExecutor::<ojas_cuda::CudaGpu>::new(&g, 0)?;
    let mut seed = 0x2545f4914f6cdd1du64;
    let mut different = 0usize;
    for round in 0..4 {
        let input: Vec<f32> = (0..numel)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed >> 40) as f32 / (1u64 << 24) as f32
            })
            .collect();
        let (x, y) = (before.run(&input)?, after.run(&input)?);
        let mut n = 0;
        for (p, q) in x.iter().zip(&y) {
            n += p.len();
            different += p.iter().zip(q).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
        }
        println!("round {round}: {n} output values, {different} different so far");
    }
    ensure!(different == 0, "the outputs differ");
    Ok(())
}
