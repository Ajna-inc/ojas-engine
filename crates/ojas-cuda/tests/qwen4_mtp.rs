//! Drafting with the Qwen4 draft block (`ojas_cuda::qwen4_run::mtp`) on the real file: the block against the plain arithmetic in
//! f64, its rows with the same bits in passes of any size, and drafted text equal to plain greedy text.
//! GPU-only and `--ignored`; `OJAS_Q4_GGUF` is the file's first part. `OJAS_Q4_NRES`: layers of `drafted_text_is_plain_text` (8).
//! `whole_model_streamed_drafts` runs only with `OJAS_Q4_PROMPT` ("1,2,3"): `OJAS_Q4_EXPECT` the plain tokens, `OJAS_Q4_DRAFTS` a round (4).
use ojas_cuda::qwen4_run::mtp::Qwen4Draft;
use ojas_cuda::qwen4_run::{Qwen4Cfg, Qwen4Opts, Qwen4Run, Residency};
use ojas_cuda::CudaGpu;
use ojas_formats::gguf::Gguf;

const D: usize = 2048;
const S: usize = 4;
const EPS: f64 = 9.999999974752427e-07f32 as f64;

fn open() -> Gguf { Gguf::open(&std::env::var("OJAS_Q4_GGUF").expect("OJAS_Q4_GGUF")).unwrap() }
fn run(layers: Vec<usize>, residency: Residency, context: usize) -> Qwen4Run {
    Qwen4Run::load(CudaGpu::new(0).expect("a CUDA box"), open(), Qwen4Opts { residency, layers: Some(layers), context, headroom: 1 << 30, ..Default::default() }).unwrap()
}

fn rng(seed: u64) -> impl FnMut() -> f32 {
    let mut s = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
    move || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; ((s >> 40) as f32 / (1u64 << 23) as f32) - 1.0 }
}
fn prompt_ids(n: usize, seed: u64) -> Vec<u32> { let mut r = rng(seed); (0..n).map(|_| 100 + (r().abs() * 60000.0) as u32).collect() }
/// Streams of the sizes the target leaves: each stream another size.
fn streams(m: usize, seed: u64) -> Vec<f32> { let mut r = rng(seed); (0..m * S * D).map(|i| (0.5 + (i / D % S) as f32) * r()).collect() }

fn hf(b: &[u8]) -> f64 { half::f16::from_le_bytes([b[0], b[1]]).to_f64() }

/// The values of `Q8_0` (8) and `Q5_K` (13) rows, of f32 and bf16, straight from the layout of the file.
fn values(ty: u32, b: &[u8]) -> Vec<f64> {
    match ty {
        0 => b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64).collect(),
        30 => b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16) as f64).collect(),
        8 => b.chunks_exact(34).flat_map(|b| (0..32).map(|i| hf(b) * (b[2 + i] as i8) as f64)).collect(),
        13 => b.chunks_exact(176).flat_map(|b| (0..256).map(|e| {
            let (j, s) = (e / 32, &b[4..16]);
            let (sc, mn) = if j < 4 { (s[j] & 63, s[4 + j] & 63) } else { ((s[4 + j] & 15) | (s[j - 4] >> 6) << 4, (s[4 + j] >> 4) | (s[j] >> 6) << 4) };
            let q = ((b[48 + 32 * (e / 64) + e % 32] >> (4 * (e % 64 / 32))) & 15) | ((b[16 + e % 32] >> (2 * (e / 64) + e % 64 / 32)) & 1) << 4;
            hf(b) * sc as f64 * q as f64 - hf(&b[2..]) * mn as f64
        })).collect(),
        _ => panic!("type {ty}"),
    }
}
fn load(g: &mut Gguf, n: &str) -> Vec<f64> { let (_, ty, b) = g.read_tensor_raw(n).unwrap(); values(ty, &b) }
fn mv(w: &[f64], x: &[f64], rows: usize) -> Vec<f64> { (0..rows).map(|r| w[r * x.len()..(r + 1) * x.len()].iter().zip(x).map(|(a, b)| a * b).sum()).collect() }
fn sig(v: f64) -> f64 { 1. / (1. + (-v).exp()) }
fn rms(v: &mut [f64], gain: &[f64]) {
    let inv = 1. / (v.iter().map(|a| a * a).sum::<f64>() / v.len() as f64 + EPS).sqrt();
    for (a, g) in v.iter_mut().zip(gain) { *a *= inv * g; }
}
fn rope(v: &mut [f64], pos: usize) {
    for i in 0..32 {
        let (s, c) = (pos as f64 * 1e7f64.powf(-(i as f64) / 32.)).sin_cos();
        let (a, b) = (v[i], v[i + 32]);
        (v[i], v[i + 32]) = (a * c - b * s, a * s + b * c);
    }
}
fn rel(a: &[f32], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut e, mut n) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) { e += (*x as f64 - y).powi(2); n += y * y; }
    (e / n).sqrt()
}

/// A read of the streams.
struct Mix { down: Vec<f64>, up: Vec<f64>, gain: Vec<f64> }
impl Mix {
    fn load(g: &mut Gguf, down: &str, up: &str, norm: &str) -> Mix {
        Mix { down: load(g, down), up: load(g, up), gain: load(g, norm) }
    }
    /// The row for the block, and the injection.
    fn read(&self, r: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let mut x = r.to_vec();
        for c in 0..S { rms(&mut x[c * D..(c + 1) * D], &self.gain[c * D..(c + 1) * D]); }
        let z = mv(&self.down, &x, self.down.len() / x.len());
        let lo: Vec<f64> = z[..256].iter().map(|v| v / 4. * sig(v / 4.)).collect();
        let gate = mv(&self.up, &lo, S * D);
        ((0..D).map(|i| (0..S).map(|c| x[c * D + i] * sig(gate[c * D + i])).sum::<f64>() / 4.).collect(), z[256..].to_vec())
    }
}
fn write(r: &mut [f64], y: &[f64], inj: &[f64]) { for c in 0..S { for i in 0..D { r[c * D + i] += y[i] * 2. * sig(inj[c] / 4.); } } }

/// The draft block, plainly, on rows from position 0 on (fewer than 2,048 cells: the attention sees them all).
struct Block { eh: Vec<f64>, en: Vec<f64>, hn: Vec<f64>, a: Mix, f: Mix, o: Mix, w: Vec<Vec<f64>>, qn: Vec<f64>, kn: Vec<f64>, router: Vec<f64>, gate: Vec<f64>, routed: Vec<(u32, Vec<u8>)>, shared: Vec<Vec<f64>> }
impl Block {
    fn load(g: &mut Gguf, l: usize) -> Block {
        let p = |s: &str| format!("blk.{l}.{s}.weight");
        let mix = |g: &mut Gguf, s: &str| Mix::load(g, &p(&format!("{s}_down_inject")), &p(&format!("{s}_up")), &p(&format!("{s}_norm")));
        Block { a: mix(g, "hc_attn"), f: mix(g, "hc_ffn"), o: Mix::load(g, &p("nextn.hc_head_down"), &p("nextn.hc_head_up"), &p("nextn.hc_head_norm")),
            eh: load(g, &p("nextn.eh_proj")), en: load(g, &p("nextn.enorm")), hn: load(g, &p("nextn.hnorm")),
            w: ["attn_q", "attn_k", "attn_v", "attn_output"].iter().map(|n| load(g, &p(n))).collect(), qn: load(g, &p("attn_q_norm")), kn: load(g, &p("attn_k_norm")),
            router: load(g, &p("ffn_gate_inp")), gate: load(g, &p("ffn_gate_inp_shexp")),
            routed: ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"].iter().map(|n| { let (_, ty, b) = g.read_tensor_raw(&p(n)).unwrap(); (ty, b) }).collect(),
            shared: ["ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"].iter().map(|n| load(g, &p(n))).collect() }
    }

    fn experts(&self, x: &[f64]) -> Vec<f64> {
        let l = mv(&self.router, x, 256);
        let sum: f64 = l.iter().map(|v| v.exp()).sum();
        let mut ids: Vec<usize> = (0..256).collect();
        ids.sort_by(|a, b| l[*b].total_cmp(&l[*a]).then(a.cmp(b)));
        ids.truncate(8);
        let used: f64 = ids.iter().map(|e| l[*e].exp() / sum).sum();
        let glu = |g: &[f64], u: &[f64], d: &[f64], f: f64, y: &mut [f64]| {
            let a: Vec<f64> = mv(g, x, 512).iter().zip(mv(u, x, 512)).map(|(g, u)| g * sig(*g) * u).collect();
            for (o, v) in y.iter_mut().zip(mv(d, &a, D)) { *o += f * v; }
        };
        let mut y = vec![0f64; D];
        for &e in &ids {
            let t: Vec<Vec<f64>> = self.routed.iter().map(|(ty, b)| { let n = b.len() / 256; values(*ty, &b[e * n..(e + 1) * n]) }).collect();
            glu(&t[0], &t[1], &t[2], l[e].exp() / sum / used, &mut y);
        }
        let g = sig(mv(&self.gate, x, 1)[0]);
        glu(&self.shared[0], &self.shared[1], &self.shared[2], g, &mut y);
        y
    }

    /// The block's own streams after every row, and the last row for the head.
    fn run(&self, h: &[f32], emb: &[Vec<f32>]) -> (Vec<f64>, Vec<f64>) {
        let (mut cells, mut out, mut last): (Vec<(Vec<f64>, Vec<f64>)>, Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new(), Vec::new());
        for (pos, e) in emb.iter().enumerate() {
            let mut e: Vec<f64> = e.iter().map(|v| *v as f64).collect();
            rms(&mut e, &self.en);
            let mut r = Vec::new();
            for c in 0..S {
                let mut s: Vec<f64> = h[(pos * S + c) * D..(pos * S + c + 1) * D].iter().map(|v| *v as f64).collect();
                rms(&mut s, &self.hn[c * D..(c + 1) * D]);
                r.extend(mv(&self.eh, &[e.clone(), s].concat(), D));
            }
            let (x, inj) = self.a.read(&r);
            let (q, mut k, v) = (mv(&self.w[0], &x, 8192), mv(&self.w[1], &x, 512), mv(&self.w[2], &x, 512));
            for t in k.chunks_mut(256) { rms(t, &self.kn); rope(t, pos); }
            cells.push((k, v));
            let mut att = Vec::new();
            for hd in 0..16 {
                let (gi, mut qh) = (hd / 8 * 256, q[hd * 512..hd * 512 + 256].to_vec());
                rms(&mut qh, &self.qn);
                rope(&mut qh, pos);
                let s: Vec<f64> = cells.iter().map(|c| (qh.iter().zip(&c.0[gi..gi + 256]).map(|(a, b)| a * b).sum::<f64>() / 16.).exp()).collect();
                let t: f64 = s.iter().sum();
                att.extend((0..256).map(|d| cells.iter().zip(&s).map(|(c, s)| s * c.1[gi + d]).sum::<f64>() / t * sig(q[hd * 512 + 256 + d])));
            }
            write(&mut r, &mv(&self.w[3], &att, D), &inj);
            let (x, inj) = self.f.read(&r);
            write(&mut r, &self.experts(&x), &inj);
            last = self.o.read(&r).0;
            out.extend(r);
        }
        (out, last)
    }
}

#[test]
#[ignore]
fn block_matches_the_cpu() {
    let m = 11;
    let mut g = open();
    let l = Qwen4Cfg::from_gguf(&g).unwrap().n_layer;
    let (h, tokens) = (streams(m, 3), prompt_ids(m, 4));
    let emb = g.read_rows("token_embd.weight", &tokens.iter().map(|t| *t as usize).collect::<Vec<_>>()).unwrap();
    let mut r = run(vec![0], Residency::Streamed, 256);
    let mut d = Qwen4Draft::load(&mut r).unwrap();
    println!("the block: {:.2} GiB on the card", d.bytes().0 as f64 / (1u64 << 30) as f64);
    let (own, logits, t) = d.test_pass(&mut r, &h, &tokens, 0).unwrap();
    let head = { let (_, ty, b) = g.read_tensor_raw("output.weight").unwrap(); assert_eq!(ty, 8); b };
    let (want, last) = Block::load(&mut g, l).run(&h, &emb);
    // the short head: the first tokens, then the last 512
    let (rb, vocab) = (D / 32 * 34, head.len() / (D / 32 * 34));
    let of: Vec<usize> = (0..d.head_tokens).chain(vocab - 512..vocab).collect();
    assert_eq!(of.len(), logits.len());
    let lg: Vec<f64> = of.iter().map(|w| mv(&values(8, &head[w * rb..(w + 1) * rb]), &last, 1)[0]).collect();
    let best = of[(0..lg.len()).max_by(|a, b| lg[*a].total_cmp(&lg[*b])).unwrap()];
    let per: Vec<f64> = (0..m).map(|i| rel(&own[i * S * D..(i + 1) * S * D], &want[i * S * D..(i + 1) * S * D])).collect();
    let worst = per.iter().cloned().fold(0.0, f64::max);
    println!("streams, worst row {worst:.2e}; logits {:.2e}; choice {t}, plain {best}", rel(&logits, &lg));
    assert!(worst < 1e-3 && rel(&logits, &lg) < 1e-3, "{per:?}");
    assert_eq!(t as usize, best);
}

#[test]
#[ignore]
fn rows_keep_their_bits() {
    let (h, tokens) = (streams(16, 5), prompt_ids(16, 6));
    let mut r = run(vec![0], Residency::Streamed, 256);
    let mut d = Qwen4Draft::load(&mut r).unwrap();
    let w = S * D;
    let mut by = |step: usize| -> (Vec<u32>, Vec<u32>) {
        let (mut own, mut lg) = (Vec::new(), Vec::new());
        for at in (0..16).step_by(step) {
            let n = step.min(16 - at);
            let (o, l, _) = d.test_pass(&mut r, &h[at * w..(at + n) * w], &tokens[at..at + n], at).unwrap();
            own.extend(o.iter().map(|v| v.to_bits()));
            lg = l.iter().map(|v| v.to_bits()).collect();
        }
        (own, lg)
    };
    let one = by(1);
    for step in [2, 3, 4, 5, 7, 8, 11, 16] { assert!(by(step) == one, "passes of {step}: other bits than one by one"); }
}

fn bits(r: &Qwen4Run) -> Vec<u32> { r.last_logits().unwrap().iter().map(|v| v.to_bits()).collect() }

/// The card's embeddings are the file reader's, bit for bit.
#[test]
#[ignore]
fn embeddings_are_the_files() {
    let mut r = run(vec![0], Residency::Streamed, 256);
    let mut d = Qwen4Draft::load(&mut r).unwrap();
    let mut g = open();
    let mut x = rng(12);
    for round in 0..64 {
        let mut t: Vec<u32> = (0..16).map(|_| ((x() * 0.5 + 0.5) * 248319.0) as u32).collect();
        if round == 0 { (t[0], t[1]) = (0, 248319); }
        let want: Vec<u32> = g.read_rows("token_embd.weight", &t.iter().map(|t| *t as usize).collect::<Vec<_>>()).unwrap().into_iter().flatten().map(|v| v.to_bits()).collect();
        let got: Vec<u32> = d.test_embed(&r, &t).unwrap().iter().map(|v| v.to_bits()).collect();
        assert!(got == want, "{t:?}");
    }
}

#[test]
#[ignore]
fn drafted_text_is_plain_text() {
    let n_layers: usize = std::env::var("OJAS_Q4_NRES").unwrap_or("8".into()).parse().unwrap();
    let mut r = run((0..n_layers).collect(), Residency::Resident, 512);
    let mut d = Qwen4Draft::load(&mut r).unwrap();
    let n = 48;
    for (len, seed) in [(1, 8), (21, 9), (32, 10)] {
        let prompt = prompt_ids(len, seed);
        let plain = r.generate(&prompt, n, &[]).unwrap();
        let end = bits(&r);
        println!("prompt of {len}: {} different tokens in {n}", plain.iter().collect::<std::collections::HashSet<_>>().len());
        for record in [true, false] {
            d.record = record;
            // the block's own drafts, then drafts that are right but for some places; `None`: as many as the text allows
            for (k, wrong) in [(Some(1), 0), (Some(4), 0), (Some(15), 0), (Some(1), 3), (Some(3), 5), (Some(7), 4), (Some(7), 9), (Some(15), 11), (Some(15), 1000),
                               (None, 0), (None, 9), (None, 1000), (Some(0), 0)] {
                let text = plain.clone();
                d.swap = (wrong > 0).then(|| Box::new(move |i: usize, _: u32| if i % wrong == wrong - 1 { text[i] ^ 1 } else { text[i] }) as Box<dyn FnMut(usize, u32) -> u32>);
                let (got, st) = r.generate_drafted(&mut d, &prompt, n, &[], k).unwrap();
                println!("  recorded {record}, {k:?} drafts, wrong at every {wrong}: {st:?}");
                assert_eq!(got, plain, "recorded {record}, {k:?} drafts, wrong at every {wrong}");
                // the state is that of plain decoding: the last token gives the same logits
                r.forward(&got[n - 1..]).unwrap();
                assert!(bits(&r) == end, "recorded {record}, {k:?} drafts, wrong at every {wrong}: other logits after the text");
            }
        }
        // recorded and launched make the same drafts
        d.swap = None;
        let mut made = Vec::new();
        for record in [true, false] {
            d.record = record;
            let seen = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
            let s = seen.clone();
            d.swap = Some(Box::new(move |i, t| { s.borrow_mut().push((i, t)); t }));
            r.generate_drafted(&mut d, &prompt, n, &[], Some(5)).unwrap();
            made.push(seen.borrow().clone());
        }
        assert_eq!(made[0], made[1], "the drafts of recorded steps");
        // a stop token among right drafts
        d.record = true;
        let stop = plain[n / 2];
        let first = plain.iter().position(|t| *t == stop).unwrap();
        let text = plain.clone();
        d.swap = Some(Box::new(move |i, _| text[i]));
        assert_eq!(r.generate_drafted(&mut d, &prompt, n, &[stop], Some(7)).unwrap().0, plain[..=first]);
    }
}

/// The calls an engine makes, in any order: prompts read in pieces, plain steps and rounds of drafts one after the other. The text is
/// that of plain decoding, and the first draft of a round is the one made at that place when every step is a round: the block has
/// read the same rows. With the prompt by the many-row kernels in one piece or two as well (a text of its own).
#[test]
#[ignore]
fn steps_and_rounds_mix() {
    use std::collections::HashMap;
    let mut r = run((0..8).collect(), Residency::Resident, 512);
    let mut d = Qwen4Draft::load(&mut r).unwrap();
    let (prompt, n) = (prompt_ids(150, 31), 160);
    let last = prompt.len() - 1;
    let first: std::rc::Rc<std::cell::RefCell<HashMap<usize, u32>>> = Default::default();
    for many in [None, Some(ojas_cuda::qwen4_run::prompt::PromptOpts::default())] {
        let mut texts: Vec<Vec<u32>> = Vec::new();
        let mut drafts: Vec<HashMap<usize, u32>> = Vec::new();
        // plain steps in a row between two rounds; and where the prompt is cut
        for (plain, cuts) in [(0usize, vec![last]), (1, vec![96, last]), (3, vec![64, 128, last]), (70, vec![96, last]), (usize::MAX, vec![last])] {
            first.borrow_mut().clear();
            let f = first.clone();
            let base = std::rc::Rc::new(std::cell::Cell::new(0usize));
            let b = base.clone();
            d.swap = Some(Box::new(move |i, t| { if i == b.get() { f.borrow_mut().insert(i, t); } t }));
            r.begin(&mut d, plain != usize::MAX).unwrap();
            let mut at = 0;
            for c in &cuts { r.read(&mut d, &prompt[at..*c], many.filter(|_| c - at >= 32)).unwrap(); at = *c; }
            let (mut out, mut cur, mut steps) = (Vec::new(), prompt[last], 0);
            while out.len() < n {
                if steps < plain { out.push(r.step(&mut d, cur).unwrap()); steps += 1; }
                else { base.set(out.len()); out.extend(r.round(&mut d, cur, Some(1 + out.len() % 5), usize::MAX, &[], out.len()).unwrap()); steps = 0; }
                cur = out[out.len() - 1];
            }
            out.truncate(n);
            println!("many-row {}, {plain} steps between rounds: {} first drafts, {:?}", many.is_some(), first.borrow().len(), d.stats);
            texts.push(out);
            drafts.push(first.borrow().clone());
        }
        if many.is_none() { assert_eq!(texts[0], r.generate(&prompt, n, &[]).unwrap(), "the runner's own steps"); }
        for i in 1..texts.len() {
            assert_eq!(texts[i], texts[0], "text {i}");
            let both: Vec<usize> = drafts[i].keys().filter(|k| drafts[0].contains_key(k)).cloned().collect();
            println!("  {} places in common", both.len());
            for k in both { assert_eq!(drafts[i][&k], drafts[0][&k], "the draft at {k}, way {i}"); }
        }
    }
}

/// Milliseconds of a round of k right drafts, its parts, and of the plain step (k 0), all recorded, with the short head
/// and the whole one. The text is made once before, so the n-gram rows come from memory; the first run of each kind makes the recordings and is not counted.
#[test]
#[ignore]
fn drafting_speed() {
    let n_layers: usize = std::env::var("OJAS_Q4_NRES").unwrap_or("20".into()).parse().unwrap();
    let mut r = run((0..n_layers).collect(), Residency::Resident, 1024);
    let mut d = Qwen4Draft::load(&mut r).unwrap();
    println!("{n_layers} layers {:.2} GiB, draft block and embeddings {:?} MB", r.resident_bytes() as f64 / (1u64 << 30) as f64, (d.bytes().0 >> 20, d.bytes().1 >> 20));
    let (prompt, n) = (prompt_ids(32, 21), 194);
    let plain = r.generate(&prompt, n, &[]).unwrap();
    let t0 = std::time::Instant::now();
    assert_eq!(r.generate(&prompt, n, &[]).unwrap(), plain);
    println!("the runner's own plain step, waiting for every launch: {:.3} ms a token (prompt included)", t0.elapsed().as_secs_f64() * 1e3 / n as f64);
    // `OJAS_Q4_KS` ("0,1,2"): the drafts of the rounds timed, `OJAS_Q4_WHOLE_HEAD=1` for the whole head as well
    let ks: Vec<usize> = std::env::var("OJAS_Q4_KS").unwrap_or("0,1,3,5,7".into()).split(',').map(|v| v.parse().unwrap()).collect();
    let heads: &[(usize, bool)] = if std::env::var("OJAS_Q4_WHOLE_HEAD").is_ok_and(|v| v == "1") { &[(65536, true), (248320, false)] } else { &[(65536, true)] };
    for &(head, short) in heads {
        (d.head_tokens, d.always_short) = (head, short);
        for &k in &ks {
            let mut best: Option<[f64; 3]> = None;
            for round in 0..8 {
                let text = plain.clone();
                d.swap = Some(Box::new(move |i, _| text[i]));
                let (got, st) = r.generate_drafted(&mut d, &prompt, n, &[], Some(k)).unwrap();
                assert_eq!(got, plain);
                if round == 0 { continue; }
                let ms = |s: f64| s * 1e3 / st.rounds as f64;
                let v = [ms(st.draft_s), ms(st.verify_s), ms(st.gather_s)];
                if best.is_none_or(|b| v.iter().sum::<f64>() < b.iter().sum()) { best = Some(v); }
                if round == 7 {
                    let b = best.unwrap();
                    println!("head {head}, k {k}: drafts {:.3} ms ({:.3} a pass), window of {} rows {:.3} ms ({:.4} a layer), n-gram rows {:.3} ms; short head in {} of {} rounds",
                             b[0], b[0] / k.max(1) as f64, k + 1, b[1], b[1] / n_layers as f64, b[2], st.short, st.rounds);
                }
            }
        }
    }
}

#[test]
#[ignore]
fn whole_model_streamed_drafts() {
    let list = |v: &str| std::env::var(v).ok().map(|s| s.split(',').map(|t| t.trim().parse::<u32>().unwrap()).collect::<Vec<_>>());
    let Some(prompt) = list("OJAS_Q4_PROMPT") else { println!("no OJAS_Q4_PROMPT: not run"); return };
    let want = list("OJAS_Q4_EXPECT").expect("OJAS_Q4_EXPECT");
    let k = std::env::var("OJAS_Q4_DRAFTS").unwrap_or("4".into()).parse().unwrap();
    let mut r = run((0..40).collect(), Residency::Streamed, 512);
    let mut d = Qwen4Draft::load(&mut r).unwrap();
    let (got, st) = r.generate_drafted(&mut d, &prompt, want.len(), &[], Some(k)).unwrap();
    println!("TOKENS {got:?}\n{st:?}");
    assert_eq!(got, want);
}

/// The whole model, resident (a card of 24 GiB with little else on it), against ids from a reference: `OJAS_Q4_CASES` is a file with a line
/// `prompt ids ; reference ids (prompt and what follows)` for each prompt. Each prompt is read and decoded 32 tokens four ways: the runner's
/// eager step, the recorded plain step (`Some(0)`), drafts (`None`), and a prompt read by the many-row kernels followed by eager steps.
/// For each, how many tokens agree with the reference's, position by position, and how long the agreeing run at the start is.
#[test]
#[ignore]
fn three_prompts() {
    use ojas_cuda::qwen4_run::prompt::PromptOpts;
    let cases = std::fs::read_to_string(std::env::var("OJAS_Q4_CASES").expect("OJAS_Q4_CASES")).unwrap();
    let ids = |s: &str| s.trim().trim_matches(|c| c == '[' || c == ']').split(',').filter(|t| !t.trim().is_empty()).map(|t| t.trim().parse::<u32>().unwrap()).collect::<Vec<_>>();
    let n: usize = std::env::var("OJAS_Q4_N").ok().map(|v| v.parse().unwrap()).unwrap_or(32);
    // `OJAS_Q4_ONLY`: the prompts (1 2 3) and `OJAS_Q4_MODES` (eager,plain,draft,chunk) to run
    let only: Vec<usize> = std::env::var("OJAS_Q4_ONLY").unwrap_or("1,2,3".into()).split(',').map(|v| v.parse().unwrap()).collect();
    let modes = std::env::var("OJAS_Q4_MODES").unwrap_or("eager,plain,draft,chunk".into());
    let mode = |m: &str| modes.split(',').any(|x| x == m);
    let t0 = std::time::Instant::now();
    // as many layers on the card as it has room for (other jobs share it); the rest are read from the file for each step
    let gpu = CudaGpu::new(0).unwrap();
    let free = gpu.mem_info().unwrap().0 as f64 / (1u64 << 30) as f64;
    let n_res: usize = std::env::var("OJAS_Q4_NRES").ok().map(|v| v.parse().unwrap()).unwrap_or_else(|| (((free - 3.6) / 0.52).floor().max(0.0) as usize).min(40));
    let mut r = Qwen4Run::load(gpu, open(), Qwen4Opts { residency: if n_res >= 40 { Residency::Resident } else { Residency::Layers(n_res) }, context: 512, headroom: 1500 << 20, ..Default::default() }).unwrap();
    let mut d = Qwen4Draft::load(&mut r).unwrap();
    println!("{n_res} of 40 layers on the card ({free:.1} GiB free), loaded in {:.0} s", t0.elapsed().as_secs_f64());
    for (i, line) in cases.lines().filter(|l| l.contains(';')).enumerate().filter(|(i, _)| only.contains(&(i + 1))) {
        let (p, rf) = line.split_once(';').unwrap();
        let (prompt, rf) = (ids(p), ids(rf));
        if let Ok(pl) = std::env::var("OJAS_Q4_PLENS") {
            // the two readings of the first `len` tokens of the prompt, for a number of lengths
            for len in pl.split(',').map(|v| v.parse::<usize>().unwrap()) {
                r.reset().unwrap();
                let a = r.forward(&prompt[..len]).unwrap();
                let la = r.last_logits().unwrap();
                r.reset().unwrap();
                let b = r.forward_prompt(&prompt[..len], ojas_cuda::qwen4_run::prompt::PromptOpts::default()).unwrap();
                let lb = r.last_logits().unwrap();
                let sm = |l: &[f32]| { let m = l.iter().cloned().fold(f32::MIN, f32::max) as f64; let e: Vec<f64> = l.iter().map(|v| (*v as f64 - m).exp()).collect(); let z: f64 = e.iter().sum(); e.into_iter().map(|v| v / z).collect::<Vec<_>>() };
                let (pa, pb) = (sm(&la), sm(&lb));
                let kl: f64 = pa.iter().zip(&pb).map(|(x, y)| if *x > 1e-12 { x * (x / y.max(1e-300)).ln() } else { 0.0 }).sum();
                println!("{len} tokens: first token {a} and {b}; KL {kl:.3e}, largest logit difference {:.3}", la.iter().zip(&lb).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max));
            }
            continue;
        }
        let want: Vec<u32> = rf[prompt.len()..].iter().take(n).cloned().collect();
        let report = |name: &str, got: &[u32], extra: String| {
            let same = got.iter().zip(&want).filter(|(a, b)| a == b).count();
            let run = got.iter().zip(&want).take_while(|(a, b)| a == b).count();
            println!("prompt {} ({} tokens), {name}: {same} of {} tokens equal the reference's, the first {run} in a row{extra}", i + 1, prompt.len(), want.len());
            got.iter().zip(&want).position(|(a, b)| a != b).map(|k| println!("   first difference at token {k}: {} against the reference's {}", got[k], want[k]));
        };
        let (mut eager_tok, mut eager_len) = (Vec::<u32>::new(), 0usize);
        if mode("eager") {
        let t = std::time::Instant::now();
        let eager = r.generate(&prompt, want.len(), &[]).unwrap();
        eager_tok = eager.clone(); eager_len = eager.len();
        report("eager step", &eager, format!(" ({:.0} ms a token)", t.elapsed().as_secs_f64() * 1e3 / want.len() as f64));
        }
        if let Some(k) = (0..want.len().min(eager_len)).find(|&k| eager_tok[k] != want[k]) {
            // what the logits are at the first difference, given the reference's own text before it
            r.reset().unwrap();
            let mut cx = prompt.clone();
            cx.extend_from_slice(&want[..k]);
            r.forward(&cx).unwrap();
            let l = r.last_logits().unwrap();
            let mut top: Vec<(usize, f32)> = l.iter().cloned().enumerate().collect();
            top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            println!("   the logits there, after the reference's text: {:?}; reference's {} is {:.3}", &top[..3], want[k], l[want[k] as usize]);
        }
        if mode("plain") {
        let t = std::time::Instant::now();
        let (plain, _) = r.generate_drafted(&mut d, &prompt, want.len(), &[], Some(0)).unwrap();
        report("recorded plain step", &plain, format!(" ({:.1} ms a token)", t.elapsed().as_secs_f64() * 1e3 / want.len() as f64));
        }
        if mode("draft") {
        let t = std::time::Instant::now();
        let (dr, st) = r.generate_drafted(&mut d, &prompt, want.len(), &[], None).unwrap();
        report("drafted", &dr, format!(" ({:.1} ms a token; {} rounds, {} drafts, {} accepted, {} of the rounds with the short head)", t.elapsed().as_secs_f64() * 1e3 / want.len() as f64, st.rounds, st.drafted, st.accepted, st.short));
        }
        if mode("chunk") {
        // the first logits of the two readings of the prompt, side by side
        {
            r.reset().unwrap();
            let a = r.forward(&prompt).unwrap();
            let la = r.last_logits().unwrap();
            r.reset().unwrap();
            let b = r.forward_prompt(&prompt, ojas_cuda::qwen4_run::prompt::PromptOpts::default()).unwrap();
            let lb = r.last_logits().unwrap();
            let sm = |l: &[f32]| { let m = l.iter().cloned().fold(f32::MIN, f32::max) as f64; let e: Vec<f64> = l.iter().map(|v| (*v as f64 - m).exp()).collect(); let z: f64 = e.iter().sum(); e.into_iter().map(|v| v / z).collect::<Vec<_>>() };
            let (pa, pb) = (sm(&la), sm(&lb));
            let kl: f64 = pa.iter().zip(&pb).map(|(x, y)| if *x > 1e-12 { x * (x / y.max(1e-300)).ln() } else { 0.0 }).sum();
            let maxd = la.iter().zip(&lb).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            println!("prompt {}: first token {a} (sixteen-row reading) and {b} (many-row reading); KL {kl:.3e}, largest logit difference {maxd:.3}; logits {:.3} and {:.3}", i + 1, la[a as usize], lb[b as usize]);
        }
        r.reset().unwrap();
        let mut next = r.forward_prompt(&prompt, PromptOpts::default()).unwrap();
        let mut ch = vec![next];
        while ch.len() < want.len() { next = r.forward(&[next]).unwrap(); ch.push(next); }
        report("prompt in many-row chunks, then eager steps", &ch, String::new());
        }
    }
}
