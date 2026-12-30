//! Time and bits of a many-row prompt read of Qwen4: `qwen4_bits MODEL.gguf TOKENS TEXT.txt [reps]`.
//! Reads the first TOKENS ids of the text (cycled) by the many-row kernels (`OJAS_QWEN4_PROMPT=1`), times it, then
//! prints a hash of the f32 bits of the logits of the next two rows, which go in one by one: equal hashes = equal bits.
use ojas_core::Model;
use ojas_formats::gguf::Gguf;
use ojas_tokenize::Bpe;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (model, n, file) = (&a[0], a[1].parse::<usize>()?, &a[2]);
    let reps = a.get(3).map_or(3, |v| v.parse().unwrap());
    // `A=1,B=2:A=3:`: the variables take these values in the first rep, those in the second, the first again ... (the kernels read them at each reading)
    let toggle: Option<Vec<String>> = a.get(4).map(|v| v.split(':').map(String::from).collect());
    let g = Gguf::open(model)?;
    let bpe = Bpe::from_gguf(&g);
    let base: Vec<u32> = bpe.encode(&std::fs::read_to_string(file)?).into_iter().map(|v| v as u32).collect();
    let ids: Vec<u32> = base.iter().cycle().take(n).cloned().collect();
    std::env::set_var("OJAS_QWEN4_PROMPT", "1");
    let m = ojas_cuda::CudaQwen4::load(model, n + 64)?;
    let mut best = f64::MAX;
    for r in 0..reps {
        if let Some(t) = &toggle {
            let set = &t[r % t.len()];
            println!("rep {r} with [{set}]");
            for kv in set.split(',').filter(|kv| !kv.is_empty()) { let (k, v) = kv.split_once('=').unwrap(); std::env::set_var(k, v); }
        }
        let t = Instant::now();
        m.prefill(&ids, 0);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        best = best.min(ms);
        m.profile_report(&format!("prefill {n} rep {r}"));
        let mut h = 0xcbf29ce484222325u64;
        let mut firsts = Vec::new();
        for p in n..n + 2 {
            let l = m.forward_logits(ids[p % n], p).expect("logits");
            for v in &l { h = (h ^ v.to_bits() as u64).wrapping_mul(0x100000001b3); }
            firsts.push(l[..4].to_vec());
        }
        println!("rep {r}: {n} tokens read in {ms:.1} ms; logits hash {h:016x} {firsts:?}");
    }
    println!("best {best:.1} ms");
    Ok(())
}
