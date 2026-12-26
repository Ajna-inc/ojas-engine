//! LTX 2.3's text path on the CPU against the reference implementation's own classes (`tools/ltx/text23_reference.py`, tiny random weights): the
//! Gemma 3 stack read at every layer, the dual linear feature extractor over the attended rows, and the two embeddings
//! connectors. `OJAS_LTX23_TEXT_REF` is the folder that script wrote, `OJAS_GEMMA_REF` the one `tools/gemma/reference.py` wrote.
//! Without them the test passes without running.

use ojas_diffusion::ltx::{model, LtxConfig};
use ojas_diffusion::textenc::{ltx, prompt, reference, weights::Weights, Target, Tokenizer};
use ojas_formats::gguf::Gguf;
use ojas_formats::safetensors::SafeTensors;

fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length");
    let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    (num / b.iter().map(|y| y * y).sum::<f32>()).sqrt()
}

#[test]
fn ltx23_text_path_matches_reference() {
    let (Ok(dir), Ok(gemma)) = (std::env::var("OJAS_LTX23_TEXT_REF"), std::env::var("OJAS_GEMMA_REF")) else { return };
    let w = Weights::open(&format!("{gemma}/gemma3-all.safetensors")).unwrap();
    let tokenizer = w.gemma_spiece().unwrap();
    let checkpoint = format!("{dir}/ltx23_checkpoint.safetensors");
    let projection = ltx::Projection::open(&checkpoint).unwrap();
    let mut g = Gguf::open_safetensors(&checkpoint, "model.diffusion_model.").unwrap();
    let c = LtxConfig::from_gguf(&g).unwrap();
    let io = SafeTensors::open(&format!("{dir}/io.safetensors")).unwrap();
    let prompts: Vec<String> = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/prompts.json")).unwrap()).unwrap();
    let d = w.shape.d;
    let (mut worst_proj, mut worst_conn) = (0.0f32, 0.0f32);
    for (i, text) in prompts.iter().enumerate() {
        let p = prompt(Target::Gemma3All, &Tokenizer::Gemma(&tokenizer), text).unwrap();
        let states = reference::encode(&w, Target::Gemma3All, &p).unwrap();
        let attended = p.real - p.start;
        let tail = ltx::attended_rows(&states, p.rows, attended);
        let layers = states.len() / p.rows / d;
        let got = ltx::project(&projection, tail, attended, layers, d).unwrap();
        let want = io.f32(&format!("proj{i}")).unwrap();
        let e = rel_l2(&got, &want);
        let connected = model::connect(&mut g, &c, &got).unwrap();
        let ec = rel_l2(&connected, &io.f32(&format!("conn{i}")).unwrap());
        eprintln!("prompt {i}: {attended} rows, projections rel-L2 {e:.2e}, connectors {ec:.2e}");
        worst_proj = worst_proj.max(e);
        worst_conn = worst_conn.max(ec);
    }
    assert!(worst_proj < 2e-3 && worst_conn < 2e-3, "projections {worst_proj}, connectors {worst_conn}");
}
