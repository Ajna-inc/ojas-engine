//! Greedy exactness and speed of drafted-and-verified decoding on the CUDA qwen35 decoder, in one
//! process (one model load): for every prompt file, plain greedy decoding (`forward_id` in a
//! loop, the non-speculative reference) and `EngineCore`'s speculative loop, token ids compared,
//! tokens per second for both and the verify counters.
//!
//! ```text
//! spec_gate MODEL.gguf [--draft DFLASH.gguf] -n 128 [-c CONTEXT] [-r REPS] [--probe] [--raw] [--show] [--depths 1,3,7] PROMPT.txt...
//! ```
//! `--raw` feeds the prompt text as it is, without the chat template (as a completion server does).
//! `--probe` times single steps after each prompt first.
//! `--once` runs plain decoding once a prompt instead of checking it against itself; `--show` prints the text.
//! `OJAS_CUDA_PROFILE=1` adds the kernels' times (and slows everything).
//! Needs `--features cuda` and a card; run under the GPU lock. The reference and the speculative
//! run share the process, so the speculation switches (`OJAS_NO_SPEC`, ...) are the ones in the
//! environment; the plain side never calls the batched paths.
use ojas_core::Model;
use ojas_formats::gguf::Gguf;
use ojas_infer::EngineCore;
use ojas_tokenize::Bpe;

/// The decoder with the prompt already in it: a prefill puts the recurrent state after the
/// prompt back (keys and values are addressed by position and still there) instead of running
/// the prompt again. Every run the gate compares so decodes from the very same state; a second
/// prefill need not reproduce the first bit for bit (its split-K kernels add floats in the order
/// the blocks finish), and a near tie then falls either way without any speculation.
struct Primed<'a>(&'a ojas_cuda::CudaSsm);

impl Model for Primed<'_> {
    fn context_capacity(&self) -> usize { self.0.context_capacity() }
    fn n_layers(&self) -> usize { self.0.n_layers() }
    fn hidden_dim(&self) -> usize { self.0.hidden_dim() }
    fn prefill(&self, _tokens: &[u32], base_pos: usize) { if base_pos == 0 { self.0.restore_state().expect("restore"); } }
    fn forward_id(&self, token: u32, pos: usize) -> u32 { self.0.forward_id(token, pos) }
    fn forward_batch_ids(&self, tokens: &[u32], base_pos: usize) -> Option<Vec<u32>> { self.0.forward_batch_ids(tokens, base_pos) }
    fn has_mtp(&self) -> bool { self.0.has_mtp() }
    fn mtp_verify_width(&self) -> usize { self.0.mtp_verify_width() }
    fn mtp_catch_up(&self, pos: usize) -> usize { self.0.mtp_catch_up(pos) }
    fn mtp_step_cost(&self) -> Option<f64> { self.0.mtp_step_cost() }
    fn mtp_step_committed(&self, cur: u32, pos: usize) -> Option<Vec<u32>> { self.0.mtp_step_committed(cur, pos) }
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let model = args.first().expect("model path").clone();
    let (mut n, mut reps, mut prompts) = (128usize, 1usize, Vec::new());
    let mut context = 4096usize;
    let (mut do_probe, mut raw, mut show, mut once) = (false, false, false, false);
    let mut depths: Vec<usize> = Vec::new();
    let mut draft: Option<String> = None;
    let engine_depth = std::env::var("OJAS_MTP_DRAFT").ok().and_then(|v| v.parse().ok()).unwrap_or(0usize);
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-n" => { n = args[i + 1].parse()?; i += 2; }
            "--depths" => { depths = args[i + 1].split(',').map(|v| v.parse().unwrap()).collect(); i += 2; }
            "-c" => { context = args[i + 1].parse()?; i += 2; }
            "--draft" => { draft = Some(args[i + 1].clone()); i += 2; }
            "--probe" => { do_probe = true; i += 1; }
            "--once" => { once = true; i += 1; }
            "--show" => { show = true; i += 1; }
            "--raw" => { raw = true; i += 1; }
            "-r" => { reps = args[i + 1].parse()?; i += 2; }
            p => { prompts.push(p.to_string()); i += 1; }
        }
    }
    let mut g = Gguf::open(&model)?;
    let arch = g.arch();
    let bpe = Bpe::from_gguf(&g);
    let mut m = ojas_cuda::CudaSsm::load_with(&mut g, ojas_cuda::CudaSsmOpts { context, draft_block: draft.is_none(), ..Default::default() })?;
    if let Some(d) = &draft { m.attach_dflash(&mut Gguf::open(d)?)?; }
    let (free, total) = m.gpu().mem_info()?;
    println!("draft block: {} | {} MiB of {} free after load", m.has_mtp(), free >> 20, total >> 20);
    let marker = bpe.encode(if raw { "<|endoftext|>" } else { ojas_tokenize::chat_eos(&arch) });
    let eos = if let [one] = marker.as_slice() { Some(*one as u32) } else { None };
    let mut core = EngineCore::new(Primed(&m));
    core.eos = eos;
    let framed = |t: &str| if raw { t.to_string() } else { ojas_tokenize::chat_template(&arch, t) };
    let mut all_same = true;
    if do_probe {
        for p in &prompts {
            let text = std::fs::read_to_string(p)?;
            let ids: Vec<u32> = bpe.encode(&framed(&text)).into_iter().map(|v| v as u32).collect();
            println!("probe at {} tokens", ids.len());
            probe(&m, &ids);
        }
    }
    for p in &prompts {
        let text = std::fs::read_to_string(p)?;
        let ids: Vec<u32> = bpe.encode(&framed(&text)).into_iter().map(|v| v as u32).collect();
        // how far plain decoding reproduces itself over a prefill of its own
        let own = || -> anyhow::Result<(Vec<u32>, f64, f64)> {
            let t0 = std::time::Instant::now();
            m.prefill(&ids[..ids.len() - 1], 0);
            m.save_state()?;
            m.gpu().sync()?;
            let read = t0.elapsed().as_secs_f64();
            let t0 = std::time::Instant::now();
            let out = plain(&m, &ids, n, eos);
            Ok((out, read, t0.elapsed().as_secs_f64()))
        };
        // the prompt's own time stays out of plain decoding's rate
        let (first, read, spent) = own()?;
        let own_rate = first.len() as f64 / spent;
        println!("  prompt: {} tokens read in {:.3} s, {:.0} tok/s", ids.len() - 1, read, (ids.len() - 1) as f64 / read);
        let again = if once { first.clone() } else { own()?.0 };
        if let Some(at) = first.iter().zip(&again).position(|(a, b)| a != b) {
            println!("  note: plain decoding after a second prefill differs from the first at token {at} (no speculation involved)");
        }
        // warm the speculative path once, unmeasured
        let _ = core.generate_with(&ids, 24, None, &mut |_, _| {}, &mut |_| true);
        let (mut tp, mut ts) = (Vec::new(), Vec::new());
        let mut same = true;
        let mut reference = Vec::new();
        for _ in 0..reps {
            let t0 = std::time::Instant::now();
            reference = if once { first.clone() } else { plain(&m, &ids, n, eos) };
            tp.push(if once { own_rate } else { reference.len() as f64 / t0.elapsed().as_secs_f64() });
            // forced chain: an MTP step at every position, whatever the engine's own gate would do
            for &depth in depths.iter().filter(|_| m.has_mtp()) {
                m.set_mtp_depth(depth);
                if depth > 0 { m.set_dflash_block(depth + 1); }
                let ms0 = m.mtp_stats();
                let fv0 = m.verify_stats();
                let t2 = std::time::Instant::now();
                let forced = forced_mtp(&m, &ids, n, eos);
                let dt = t2.elapsed().as_secs_f64();
                let ms1 = m.mtp_stats();
                let st = ms1.steps - ms0.steps;
                let by_pos: Vec<String> = (0..16).filter(|&j| ms1.reached[j] > ms0.reached[j]).map(|j| {
                    let (a, b) = (ms1.right[j] - ms0.right[j], ms1.reached[j] - ms0.reached[j]);
                    format!("{:.2}({b})", a as f64 / b.max(1) as f64)
                }).collect();
                let v1 = m.verify_stats();
                println!("  forced MTP depth {depth}: {:.2} tok/s ({:.3}x) | steps {st} tokens per step {:.3} | draft {:.2} ms verify {:.2} ms a step | right by position {} | {}",
                    forced.len() as f64 / dt, forced.len() as f64 / dt / tp.last().unwrap(), forced.len() as f64 / st.max(1) as f64,
                    1e3 * (ms1.draft_seconds - ms0.draft_seconds) / st.max(1) as f64, 1e3 * (v1.seconds - fv0.seconds) / st.max(1) as f64, by_pos.join(" "),
                    if forced == reference { "identical" } else { "DIFFERENT" });
                same &= forced == reference;
            }
            m.set_mtp_depth(engine_depth);
            m.set_dflash_block(0);
            m.profile_report("plain decoding and the checks before");
            let (v0, m0, l0) = (m.verify_stats(), m.mtp_stats(), m.dflash_looked());
            let t1 = std::time::Instant::now();
            // the rate's clock starts when the prompt's state is in place, as a server's
            // decode rate starts after the prompt; the rate with that restore is printed next to it
            let mut t_in = t1;
            let got = core.generate_with(&ids, n, None, &mut |_, _| t_in = std::time::Instant::now(), &mut |_| true);
            let spent = t_in.elapsed().as_secs_f64();
            ts.push(got.len() as f64 / spent);
            m.profile_report("the engine's run");
            let with_restore = got.len() as f64 / t1.elapsed().as_secs_f64();
            let (v1, m1) = (m.verify_stats(), m.mtp_stats());
            println!("  engine: {:.2} tok/s ({:.3}x) | verify steps {} rows {} restores {} | mtp steps {} accepted {} | {:.2} tokens a drafted step, draft {:.2} ms verify {:.2} ms, the rest {:.2} ms a step | {with_restore:.2} tok/s with the state's restore",
                ts.last().unwrap(), ts.last().unwrap() / tp.last().unwrap(), v1.steps - v0.steps, v1.rows - v0.rows,
                v1.restores - v0.restores, m1.steps - m0.steps, m1.accepted - m0.accepted,
                1.0 + (m1.accepted - m0.accepted) as f64 / (m1.steps - m0.steps).max(1) as f64,
                1e3 * (m1.draft_seconds - m0.draft_seconds) / (m1.steps - m0.steps).max(1) as f64, 1e3 * (v1.seconds - v0.seconds) / (v1.steps - v0.steps).max(1) as f64,
                1e3 * (spent - (m1.draft_seconds - m0.draft_seconds) - (v1.seconds - v0.seconds)) / (v1.steps - v0.steps).max(1) as f64);
            let l = m.dflash_looked();
            if l[0] > l0[0] { println!("  looked up in the text: {} steps, {} drafts, {} right", l[0] - l0[0], l[1] - l0[1], l[2] - l0[2]); }
            same &= got == reference;
            if got != reference {
                let at = got.iter().zip(&reference).position(|(a, b)| a != b).unwrap_or(got.len().min(reference.len()));
                println!("  first difference at token {at}: plain {:?} spec {:?}", reference.get(at), got.get(at));
                if at < reference.len() { println!("  plain logits there: {}", top2(&m, &ids, &reference[..at])); }
            }
        }
        all_same &= same;
        if show {
            let far: Vec<String> = reference.iter().enumerate().filter(|(_, &t)| t >= 131072)
                .map(|(i, &t)| format!("{i}:{t} {:?}", String::from_utf8_lossy(&bpe.decode_bytes(t as usize)))).collect();
            println!("  tokens from 131072 on: {} of {}: {}", far.len(), reference.len(), far.join(", "));
        }
        if show { println!("  text: {:?}", String::from_utf8_lossy(&reference.iter().flat_map(|&t| bpe.decode_bytes(t as usize)).collect::<Vec<u8>>())); }
        let med = |mut v: Vec<f64>| { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[v.len() / 2] };
        println!("{} | {} tokens | {} | plain {:.2} tok/s | spec {:.2} tok/s | ratio {:.3}",
            std::path::Path::new(p).file_name().unwrap().to_string_lossy(), reference.len(),
            if same { "IDENTICAL" } else { "DIFFERENT" }, med(tp.clone()), med(ts.clone()), med(ts) / med(tp));
    }
    let (free, total) = m.gpu().mem_info()?;
    println!("{} MiB of {} free at the end", free >> 20, total >> 20);
    println!("{}", if all_same { "ALL IDENTICAL" } else { "MISMATCH" });
    std::process::exit(if all_same { 0 } else { 1 });
}

/// The two best tokens of plain decoding after `ids` and `out`, with their logits: a gap at the
/// size of the kernels' rounding is a tie broken the other way, a wide one a wrong state.
fn top2(m: &ojas_cuda::CudaSsm, ids: &[u32], out: &[u32]) -> String {
    m.restore_state().expect("restore");
    let (mut cur, mut pos) = (*ids.last().unwrap(), ids.len() - 1);
    for &t in out { m.forward_id(cur, pos); cur = t; pos += 1; }
    let l = m.step_logits(cur, pos).expect("logits");
    let mut by: Vec<usize> = (0..l.len()).collect();
    by.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
    format!("{} {:.5}, {} {:.5}, gap {:.5}", by[0], l[by[0]], by[1], l[by[1]], l[by[0]] - l[by[1]])
}

/// Greedy decoding with an MTP step at every position.
fn forced_mtp(m: &ojas_cuda::CudaSsm, ids: &[u32], n: usize, eos: Option<u32>) -> Vec<u32> {
    m.restore_state().expect("restore");
    let (mut cur, mut pos, mut out) = (*ids.last().unwrap(), ids.len() - 1, Vec::new());
    'run: while out.len() < n {
        for t in m.mtp_step(cur, pos).expect("mtp step") {
            pos += 1;
            out.push(t);
            cur = t;
            if Some(t) == eos || out.len() >= n { break 'run; }
        }
    }
    out
}

/// Time of one plain step and of verify steps of 2 rows and more, at a fixed position.
fn probe(m: &ojas_cuda::CudaSsm, ids: &[u32]) {
    m.prefill(&ids[..ids.len() - 1], 0);
    m.save_state().expect("save");
    let pos = ids.len() - 1;
    let tok = ids[pos];
    let time = |f: &dyn Fn()| { f(); let t = std::time::Instant::now(); for _ in 0..20 { f(); } t.elapsed().as_secs_f64() * 1e3 / 20.0 };
    let t1 = time(&|| { m.decode_id(tok, pos).unwrap(); });
    println!("probe: plain step {t1:.2} ms");
    let _ = time(&|| { m.decode_id(tok, pos).unwrap(); });
    for rows in [2usize, 3, 4, 6, 8, 9, 12, 16] {
        if m.verify_ids(&vec![tok; rows], pos).is_err() { break; }
        let toks = vec![tok; rows];
        m.profile_report("discard");
        let tv = time(&|| { m.verify_ids(&toks, pos).unwrap(); });
        m.profile_report(&format!("verify {rows} rows x21"));
        println!("probe: verify {rows} rows {tv:.2} ms ({:.2}x a plain step)", tv / t1);
    }
    for n in [1usize, 3, 7, 11, 15].into_iter().filter(|&n| n < 8 || m.has_dflash()).filter(|_| m.has_mtp()) {
        m.set_mtp_depth(n);
        m.set_dflash_block(n + 1);
        let step = || { m.mtp_step(tok, pos).unwrap(); };
        step();
        m.profile_report("discard");
        let before = m.mtp_stats().draft_seconds;
        let ts = time(&step);
        m.profile_report(&format!("{n} drafts and their verify x21"));
        println!("probe: {n} drafts and their verify {ts:.2} ms, the drafts {:.2}", 1e3 * (m.mtp_stats().draft_seconds - before) / 21.0);
    }
    m.set_mtp_depth(0);
    m.set_dflash_block(0);
}

/// Non-speculative greedy decoding, token for token what the engine's single-step path does.
fn plain(m: &ojas_cuda::CudaSsm, ids: &[u32], n: usize, eos: Option<u32>) -> Vec<u32> {
    m.restore_state().expect("restore");
    let (mut cur, mut pos, mut out) = (*ids.last().unwrap(), ids.len() - 1, Vec::new());
    while out.len() < n {
        cur = m.forward_id(cur, pos);
        pos += 1;
        out.push(cur);
        if Some(cur) == eos { break; }
    }
    out
}
