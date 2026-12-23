//! Prompt reading at several lengths: tokens per second, and a hash of the logits that follow, to
//! compare two builds bit for bit. With `OJAS_CUDA_PROFILE=1` also the time of each kernel.
//!
//! prompt_gate MODEL.gguf [-c CONTEXT] [-r REPS] [-u CHUNK] TOKENS...
use ojas_formats::gguf::Gguf;
use ojas_core::Model;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (mut context, mut reps, mut chunk, mut lens) = (17000usize, 5usize, 0usize, Vec::new());
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-c" => { context = args[i + 1].parse()?; i += 2; }
            "-r" => { reps = args[i + 1].parse()?; i += 2; }
            "-u" => { chunk = args[i + 1].parse()?; i += 2; }
            n => { lens.push(n.parse::<usize>()?); i += 1; }
        }
    }
    let m = ojas_cuda::CudaSsm::load_with(&mut Gguf::open(&args[0])?, ojas_cuda::CudaSsmOpts { context, chunk, draft_block: false, ..Default::default() })?;
    let mut s = 12345u32;
    let ids: Vec<u32> = (0..context).map(|_| { s = s.wrapping_mul(1664525).wrapping_add(1013904223); 1000 + (s >> 8) % 100_000 }).collect();
    let (free, total) = m.gpu().mem_info()?;
    println!("{} MiB of {} free after load", free >> 20, total >> 20);
    let read = |n: usize| -> anyhow::Result<f64> {
        m.reset();
        m.gpu().sync()?;
        let t = std::time::Instant::now();
        m.prefill(&ids[..n], 0);
        m.gpu().sync()?;
        Ok(t.elapsed().as_secs_f64())
    };
    read(lens[0])?;
    for &n in &lens {
        read(n)?;
        m.profile_report("discard");
        let mut t = (0..reps).map(|_| read(n)).collect::<anyhow::Result<Vec<f64>>>()?;
        m.profile_report(&format!("{n} tokens x{reps}"));
        t.sort_by(f64::total_cmp);
        let next = m.decode_id(ids[n], n)?;
        let hash = m.last_logits()?.iter().fold(0xcbf29ce484222325u64, |h, x| (h ^ x.to_bits() as u64).wrapping_mul(0x100000001b3));
        println!("{n} tokens: {:.1} ms (best {:.1}, worst {:.1}), {:.0} tok/s | next {next}, logits {hash:016x}",
            1e3 * t[reps / 2], 1e3 * t[0], 1e3 * t[reps - 1], n as f64 / t[reps / 2]);
    }
    Ok(())
}
