//! Exactness and speed of drafted-and-verified decoding on the CUDA dense runner: for each prompt, plain greedy decoding
//! (`forward_id` in a loop) and `EngineCore`'s speculative loop (drafts looked up in the text so far, verified in one pass
//! by `forward_batch_ids`), token ids compared, tokens per second of both.
//!
//! ```text
//! dense_spec_gate MODEL.gguf [-n 128] [-c CONTEXT]
//! ```
//! Prompts are built in: texts whose continuation repeats (where drafts are right) and one that does not. Needs
//! `--features cuda` and a card; run under the GPU lock. `OJAS_NO_SPEC=1` turns the engine's drafting off, which
//! makes the second run the first again.
use ojas_core::Model;
use ojas_cuda::CudaDenseK;
use ojas_formats::gguf::Gguf;
use ojas_infer::EngineCore;
use ojas_tokenize::Bpe;

/// The runner behind a reference, as the engine core takes it by value.
struct Ref<'a>(&'a CudaDenseK);

impl Model for Ref<'_> {
    fn context_capacity(&self) -> usize { self.0.context_capacity() }
    fn n_layers(&self) -> usize { self.0.n_layers() }
    fn hidden_dim(&self) -> usize { self.0.hidden_dim() }
    fn prefill_step(&self) -> usize { self.0.prefill_step() }
    fn prefill(&self, tokens: &[u32], base_pos: usize) { self.0.prefill(tokens, base_pos) }
    fn reset_session(&self) { self.0.reset_session() }
    fn forward_id(&self, token: u32, pos: usize) -> u32 { self.0.forward_id(token, pos) }
    fn forward_logits(&self, token: u32, pos: usize) -> Option<Vec<f32>> { self.0.forward_logits(token, pos) }
    fn forward_batch_ids(&self, tokens: &[u32], base_pos: usize) -> Option<Vec<u32>> { self.0.forward_batch_ids(tokens, base_pos) }
}

const PROMPTS: [&str; 4] = [
    "1. apple\n2. apple\n3. apple\n4. apple\n5. apple\n6. apple\n7. apple\n8. apple\n9. apple\n10. apple\n11. apple\n12.",
    "fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n\nfn sub(a: i32, b: i32) -> i32 {\n    a - b\n}\n\nfn mul(a: i32, b: i32) -> i32 {\n    a * b\n}\n\nfn div(a: i32, b: i32) -> i32 {\n",
    "The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown",
    "Write one sentence about why the sea is salty, then another about the first person to cross the Atlantic by air:",
];

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let model = args.first().expect("model path").clone();
    let (mut n, mut context) = (128usize, 2048usize);
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-n" => { n = args[i + 1].parse()?; i += 2; }
            "-c" => { context = args[i + 1].parse()?; i += 2; }
            other => anyhow::bail!("unknown argument {other}"),
        }
    }
    let mut g = Gguf::open(&model)?;
    let bpe = Bpe::from_gguf(&g);
    let bos = g.meta_u32("tokenizer.ggml.bos_token_id").filter(|_| g.meta_bool("tokenizer.ggml.add_bos_token").unwrap_or(true));
    let m = CudaDenseK::load_with(&mut g, context, 1)?;
    let core = EngineCore::new(Ref(&m));
    let mut all_same = true;
    for text in PROMPTS {
        let ids: Vec<u32> = bos.into_iter().chain(bpe.encode(text).into_iter().map(|v| v as u32)).collect();
        let plain = |ids: &[u32]| {
            m.prefill(&ids[..ids.len() - 1], 0);
            let (mut cur, mut pos, mut out) = (*ids.last().unwrap(), ids.len() - 1, Vec::new());
            while out.len() < n {
                cur = m.forward_id(cur, pos);
                pos += 1;
                out.push(cur);
            }
            out
        };
        let _ = plain(&ids);
        let t0 = std::time::Instant::now();
        let reference = plain(&ids);
        let tp = reference.len() as f64 / t0.elapsed().as_secs_f64();
        let _ = core.generate_with(&ids, 24, None, &mut |_, _| {}, &mut |_| true);
        let t1 = std::time::Instant::now();
        let got = core.generate_with(&ids, n, None, &mut |_, _| {}, &mut |_| true);
        let ts = got.len() as f64 / t1.elapsed().as_secs_f64();
        let same = got == reference;
        all_same &= same;
        println!("{:?}: {} tokens | {} | plain {tp:.0} tok/s | speculative {ts:.0} tok/s | ratio {:.2}", &text[..24.min(text.len())], reference.len(),
                 if same { "IDENTICAL" } else { "DIFFERENT" }, ts / tp);
        if !same {
            let at = got.iter().zip(&reference).position(|(a, b)| a != b).unwrap_or(got.len().min(reference.len()));
            println!("  first difference at token {at}: plain {:?} speculative {:?}", reference.get(at), got.get(at));
        }
    }
    println!("{}", if all_same { "ALL IDENTICAL" } else { "MISMATCH" });
    std::process::exit(if all_same { 0 } else { 1 });
}
