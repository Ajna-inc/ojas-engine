//! What a DFlash 2 draft model proposes at every position of plain greedy decoding, for working
//! out draft policies offline and for checking the drafter against the CPU one.
//!
//! ```text
//! dflash_trace TARGET.gguf DRAFT.gguf OUT_DIR [-n 256] [--blocks 8,16] PROMPT.txt...
//! ```
//! Writes `<prompt>.json`: the prompt's and the text's ids and, for each block size and position,
//! the drafts, their confidences and the candidates (`[id, logit, score]`). With `--dump` also, for
//! the first prompt's first draft, `taps.bin`, `hidden.bin` (f32) and `dump.json`, which
//! `ojas-cpu`'s `dflash_check` example reads. Needs a card; run under the GPU lock.
use ojas_core::Model;
use ojas_cuda::{CudaSsm, CudaSsmOpts};
use ojas_formats::gguf::Gguf;
use serde_json::json;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (target, draft, out) = (&args[0], &args[1], std::path::Path::new(&args[2]));
    let (mut n, mut blocks, mut dump, mut prompts, mut i) = (256usize, vec![8usize], false, Vec::new(), 3);
    while i < args.len() {
        match args[i].as_str() {
            "-n" => { n = args[i + 1].parse()?; i += 1; }
            "--blocks" => { blocks = args[i + 1].split(',').map(|v| v.parse().unwrap()).collect(); i += 1; }
            "--dump" => dump = true,
            p => prompts.push(p.to_string()),
        }
        i += 1;
    }
    std::fs::create_dir_all(out)?;
    let mut g = Gguf::open(target)?;
    let bpe = ojas_tokenize::Bpe::from_gguf(&g);
    let mut m = CudaSsm::load_with(&mut g, CudaSsmOpts { context: 4096, draft_block: false, ..Default::default() })?;
    m.attach_dflash(&mut Gguf::open(draft)?)?;
    println!("{} MiB free after load", m.gpu().mem_info()?.0 >> 20);
    let bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    for p in &prompts {
        let ids: Vec<u32> = bpe.encode(&std::fs::read_to_string(p)?).into_iter().map(|v| v as u32).collect();
        let start = ids.len() - 1;
        m.prefill(&ids[..start], 0);
        if dump {
            dump = false;
            let taps = m.dflash_taps(0..start)?;
            let (d, lattice) = m.dflash_draft(ids[start], start, 8)?;
            std::fs::write(out.join("taps.bin"), bytes(&taps))?;
            std::fs::write(out.join("hidden.bin"), bytes(&m.dflash_hidden(8)?))?;
            std::fs::write(out.join("dump.json"), json!({"cur": ids[start], "pos": start, "tokens": d.tokens, "prob": d.prob, "lattice": lattice}).to_string())?;
        }
        let (mut text, mut cur) = (Vec::new(), ids[start]);
        for pos in start..start + n { cur = m.forward_id(cur, pos); text.push(cur); }
        let mut steps = Vec::new();
        for &b in &blocks {
            let t0 = std::time::Instant::now();
            let mut right = [0usize; 16];
            for j in 0..n {
                let cur = if j == 0 { ids[start] } else { text[j - 1] };
                let (d, lattice) = m.dflash_draft(cur, start + j, b)?;
                right[d.tokens.iter().zip(&text[j..]).take_while(|(a, b)| a == b).count()] += 1;
                steps.push(json!({"block": b, "at": j, "tokens": d.tokens, "prob": d.prob, "lattice": lattice}));
            }
            let mean: f64 = right.iter().enumerate().map(|(k, c)| (k * c) as f64).sum::<f64>() / n as f64;
            println!("{p} block {b}: right drafts from a position {mean:.2} on average, by count {right:?}, {:.2} ms a draft with its read-back", 1e3 * t0.elapsed().as_secs_f64() / n as f64);
        }
        let name = std::path::Path::new(p).file_stem().unwrap().to_string_lossy().to_string();
        std::fs::write(out.join(format!("{name}.json")), json!({"prompt": ids, "text": text, "steps": steps}).to_string())?;
    }
    m.profile_report("all");
    Ok(())
}
