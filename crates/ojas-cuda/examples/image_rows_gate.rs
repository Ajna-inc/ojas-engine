//! An image among the text of a prompt on CUDA against the CPU oracle, pass or fail.
//!
//! ```text
//! cargo run --release -p ojas-cuda --example image_rows_gate -- <model.gguf> <mmproj.gguf> [min cosine]
//! ```
//!
//! `ojas serve` sends a chat turn with an image, and `/v1/ocr` a page, through
//! `Model::prefill_rows`: text rows gathered from their ids and the vision tower's rows
//! given beside them, every row at a rotary coordinate. This runs one such prompt (a
//! ChatML head, a generated image of 6 x 4 merged tokens, an instruction) and compares
//! the next-token logits with `CpuSsm` (exact F16 weights, f32 activations) fed the
//! same rows through `forward_embeds_logits`.
//!
//! The decoder comparison uses the CUDA tower's own rows on both sides, so it measures
//! the row path alone; the tower is compared with `CpuVit` separately. The prompt runs
//! at the default chunk and at 16 rows a chunk, where the image's rows straddle chunks.
//! `prefill_embeds` over the same rows on CUDA is printed for reference.
//!
//! Pass: logits cosine at or above the floor (0.999 unless given) at both chunk sizes,
//! the oracle's top token unless its lead over the runner-up is inside the largest
//! logit difference, and tower rows at or above the floor.

use anyhow::{ensure, Context, Result};
use ojas_core::Model;
use ojas_cpu::cpu_ssm::{image_pos3, text_pos3, CpuSsm, CpuSsmOpts, RopeAt};
use ojas_cpu::CpuVit;
use ojas_cuda::{CudaSsm, CudaSsmOpts};
use ojas_formats::gguf::Gguf;

/// The image's merged token grid, columns by rows.
const GRID: (usize, usize) = (6, 4);

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(&p, &q)| p as f64 * q as f64).sum::<f64>();
    dot(a, b) / (dot(a, a).sqrt() * dot(b, b).sqrt()).max(1e-30)
}

fn max_diff(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&p, &q)| (p as f64 - q as f64).abs()).fold(0.0, f64::max)
}

/// The top index and its lead over the runner-up.
fn top(v: &[f32]) -> (usize, f64) {
    let mut order: Vec<usize> = (0..v.len()).collect();
    order.sort_by(|&a, &b| v[b].total_cmp(&v[a]));
    (order[0], (v[order[0]] - v[order[1]]) as f64)
}

/// Pixels in -1..1, the same every run.
fn pixels(n: usize) -> Vec<f32> {
    let mut s = 0x2545_F491_4F6C_DD1Du64;
    (0..n).map(|_| {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }).collect()
}

fn load_cuda(model: &str, mmproj: &str, chunk: usize, context: usize) -> Result<CudaSsm> {
    let mut g = Gguf::open(model)?;
    let mut m = CudaSsm::load_with(&mut g, CudaSsmOpts { chunk, context, ..CudaSsmOpts::default() })?;
    m.attach_vit_gguf(&mut Gguf::open(mmproj)?)?;
    Ok(m)
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() >= 3, "usage: image_rows_gate <model.gguf> <mmproj.gguf> [min cosine]");
    let (model, mmproj) = (a[1].as_str(), a[2].as_str());
    let floor: f64 = a.get(3).map(|s| s.parse()).transpose()?.unwrap_or(0.999);

    let bpe = ojas_tokenize::Bpe::from_gguf(&Gguf::open(model)?);
    let ids = |text: &str| -> Vec<u32> { bpe.encode(text).into_iter().map(|t| t as u32).collect() };
    let head = ids("<|im_start|>user\n");
    let tail = ids("Describe this image.<|im_end|>\n<|im_start|>assistant\n");
    let (nx, ny) = GRID;
    let (h, n_img) = (head.len(), nx * ny);
    let n = h + n_img + tail.len();
    // The anchored layout: the head is shifted so that the text after the image sits at
    // its cache row, where decoding continues.
    let delta = (n_img - nx.max(ny)) as u32;
    let mut pos3 = text_pos3(delta, h);
    pos3.extend(image_pos3(delta + h as u32, nx, ny));
    pos3.extend(text_pos3((h + n_img) as u32, tail.len()));
    let mut tokens = head.clone();
    tokens.extend(std::iter::repeat_n(head[0], n_img));
    tokens.extend(&tail);
    let keys = vec![0u32; n - 1];

    let cuda = load_cuda(model, mmproj, CudaSsmOpts::default().chunk, n.max(16))?;
    let d = cuda.hidden_dim();
    let (patch, merge) = cuda.vision_patch_merge().context("the projector did not attach")?;
    let (w, ht) = (nx * patch * merge, ny * patch * merge);
    let img = pixels(3 * w * ht);
    let rows = cuda.encode_image(&img, w, ht).context("no vision tower")??;
    ensure!(rows.len() == n_img * d, "the tower returned {} values for {n_img} rows of {d}", rows.len());

    // The prompt through `prefill_rows`, then the last token by id.
    let logits_of = |m: &CudaSsm| -> Result<Vec<f32>> {
        ensure!(m.prefill_rows(&tokens[..n - 1], &keys, 0, &[(h, &rows)], Some(&pos3[..n - 1])), "prefill_rows refused the prompt");
        m.forward_logits(tokens[n - 1], n - 1).context("no logits")
    };
    let whole = logits_of(&cuda)?;

    // The same rows as embeddings throughout, on CUDA and on the oracle.
    let mut cpu = CpuSsm::load_with(&mut Gguf::open(model)?, CpuSsmOpts { exact: true, layers: None })?;
    let mut x: Vec<f32> = head.iter().flat_map(|&t| cpu.embed_row(t as usize)).collect();
    x.extend(&rows);
    x.extend(tail.iter().flat_map(|&t| cpu.embed_row(t as usize)));
    ensure!(cuda.prefill_embeds(&tokens[..n - 1], &x[..(n - 1) * d], 0, Some(&pos3[..n - 1])), "prefill_embeds refused the prompt");
    let embedded = cuda.forward_logits(tokens[n - 1], n - 1).context("no logits")?;
    drop(cuda);
    let split = logits_of(&load_cuda(model, mmproj, 16, n.max(16))?)?;

    let rope: Vec<RopeAt> = pos3.iter().map(|&p| RopeAt::Sect(p)).collect();
    cpu.reset();
    let want = cpu.forward_embeds_logits(&x, &rope, 0);
    cpu.attach_vit(CpuVit::load(&mut Gguf::open(mmproj)?)?)?;
    let tower = cpu.encode_image(&img, w, ht).context("the oracle has no tower")??;

    let (top_want, lead) = top(&want);
    let mut ok = true;
    for (name, got) in [("default chunk", &whole), ("16-row chunks", &split)] {
        let (cos, diff, top_got) = (cosine(got, &want), max_diff(got, &want), top(got).0);
        println!("prefill_rows, {name}: logits cosine {cos:.7}, largest difference {diff:.3e}, top token {top_got} (oracle {top_want}, lead {lead:.3})");
        ok &= cos >= floor && (top_got == top_want || lead <= diff);
    }
    println!("prefill_embeds over the same rows on CUDA against prefill_rows: logits cosine {:.7}, largest difference {:.3e}",
        cosine(&embedded, &whole), max_diff(&embedded, &whole));
    let tower_cos = rows.chunks_exact(d).zip(tower.chunks_exact(d)).map(|(g, c)| cosine(g, c)).fold(f64::MAX, f64::min);
    println!("vision tower, {nx} x {ny} merged tokens of a {w} x {ht} image: row cosine min {tower_cos:.7}, largest difference {:.3e}", max_diff(&rows, &tower));
    ok &= tower_cos >= floor;
    println!("{} (cosine floor {floor})", if ok { "PASS" } else { "FAIL" });
    if !ok { std::process::exit(1); }
    Ok(())
}
