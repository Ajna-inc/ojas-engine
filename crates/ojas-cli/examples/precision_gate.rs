//! What a weight format costs in quality and gives in speed on the CUDA qwen35 decoder.
//!
//! ```text
//! precision_gate MODEL.gguf [options] show PROMPT.txt [TOKENS]       greedy text
//! precision_gate MODEL.gguf [options] speed TEXT.txt [PROMPT_ROWS]    first token, decode, 8-row verify
//! precision_gate MODEL.gguf [options] widths TEXT.txt [PROMPT_ROWS]          a verify's time by its rows
//! precision_gate MODEL.gguf [options] profile TEXT.txt [PROMPT_ROWS]
//! precision_gate MODEL.gguf [options] replies QUESTIONS.txt OUT.txt [TOKENS]   a chat per line, with the model's greedy reply
//! precision_gate MODEL.gguf [options] score OUT.bin TEXT.txt [WINDOWS ROWS EVERY]
//! precision_gate MODEL.gguf [options] kld BASE.kld VARIANT[/VARIANT...] [CHUNKS [FROM]]
//! precision_gate compare REFERENCE.bin OTHER.bin...
//! ```
//! Options: `--chunk N` rows a prefill pass, `--context N`, `--exact SPEC` matmuls of a Q4_K file whose
//! activations stay 16-bit (`all`, or `win,wout,wqkv,wo,gate_up,down`, each with `:lo-hi` for its layers),
//! `--exact-last N` all of them for the last N rows of a window, `--last N` score only the last N rows.
//!
//! `score` reads windows of the text as prompts and keeps the logits after every EVERY-th row; a line of
//! `=====` cuts the text into windows of its own. Passes of 16 rows take the matmuls that decoding takes.
//! `compare` gives KL(reference | other), how often both put the same token first, and the loss on the
//! text; `+-` is the standard error over windows.
//!
//! `kld` scores against a file of reference log-probabilities (`_logits_` format): the first half of each chunk is read
//! as a prompt, the second half (all but its last row is scored) goes on as one too (`prompt`), or 16 rows
//! at a time as decoding computes it (`decode`). A variant is one of the two and then, `+SPEC`
//! as `--exact`, `@N` as `--exact-last` from the end of the chunk.
use ojas_core::Model;
use ojas_cuda::{CudaSsm, CudaSsmOpts};
use ojas_formats::gguf::Gguf;
use ojas_tokenize::Bpe;
use std::io::{Read, Write};
use std::time::Instant;

struct Dump { f: std::io::BufReader<std::fs::File>, vocab: usize }
impl Dump {
    fn open(p: &str) -> anyhow::Result<Dump> {
        let mut d = Dump { f: std::io::BufReader::with_capacity(1 << 20, std::fs::File::open(p)?), vocab: 0 };
        d.vocab = d.words()?.map_or(0, |w| w[0] as usize);
        Ok(d)
    }
    fn words(&mut self) -> anyhow::Result<Option<[u32; 2]>> {
        let mut b = [0u8; 8];
        Ok(match self.f.read_exact(&mut b) {
            Ok(()) => Some([u32::from_le_bytes(b[..4].try_into()?), u32::from_le_bytes(b[4..].try_into()?)]),
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => None,
            Err(e) => return Err(e.into()),
        })
    }
    /// `[window, next token]` and the log-probabilities.
    fn row(&mut self) -> anyhow::Result<Option<([u32; 2], Vec<f32>)>> {
        let Some(w) = self.words()? else { return Ok(None) };
        let mut v = vec![0u8; self.vocab * 2];
        self.f.read_exact(&mut v)?;
        let v: Vec<f32> = v.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect();
        let mx = v.iter().fold(f32::MIN, |a, b| a.max(*b));
        let z = (v.iter().map(|x| ((x - mx) as f64).exp()).sum::<f64>().ln() + mx as f64) as f32;
        Ok(Some((w, v.iter().map(|x| x - z).collect())))
    }
}
fn first(v: &[f32]) -> usize { v.iter().enumerate().fold((0, f32::MIN), |a, (i, x)| if *x > a.1 { (i, *x) } else { a }).0 }

/// The mean over all places and its standard error over windows.
fn mean(by: &std::collections::BTreeMap<u32, (f64, [f64; 4])>, i: usize) -> (f64, f64) {
    let (n, s) = by.values().fold((0.0, 0.0), |a, v| (a.0 + v.0, a.1 + v.1[i]));
    let (m, w) = (s / n, by.len() as f64);
    (m, (by.values().map(|v| (v.1[i] - m * v.0).powi(2)).sum::<f64>() * w / (w - 1.0).max(1.0)).sqrt() / n)
}

fn compare(a: &str, b: &str) -> anyhow::Result<()> {
    let (mut fa, mut fb) = (Dump::open(a)?, Dump::open(b)?);
    anyhow::ensure!(fa.vocab == fb.vocab, "the vocabularies differ");
    let mut by = std::collections::BTreeMap::new();
    let mut kls = Vec::new();
    while let Some((wa, la)) = fa.row()? {
        let Some((wb, lb)) = fb.row()? else { anyhow::bail!("{b} is shorter") };
        anyhow::ensure!(wa == wb, "the dumps are of different text");
        let kl: f64 = la.iter().zip(&lb).map(|(p, q)| p.exp() as f64 * (p - q) as f64).sum();
        kls.push(kl);
        let (x, y) = (-la[wa[1] as usize] as f64, -lb[wa[1] as usize] as f64);
        let e = by.entry(wa[0]).or_insert((0.0, [0.0; 4]));
        e.0 += 1.0;
        for (s, v) in e.1.iter_mut().zip([kl, (first(&la) == first(&lb)) as u8 as f64, x, y - x]) { *s += v; }
    }
    kls.sort_by(f64::total_cmp);
    let [k, s, l, d] = [0, 1, 2, 3].map(|i| mean(&by, i));
    println!("{b}: {} places in {} windows | KL {:.4} +- {:.4}, median {:.4} | same first {:.2} +- {:.2} % | loss {:.4}, {:+.4} +- {:.4}",
        kls.len(), by.len(), k.0, k.1, kls[kls.len() / 2], 100.0 * s.0, 100.0 * s.1, l.0, d.0, d.1);
    Ok(())
}

/// Whether `spec` names the matmul `role` of layer `l`.
fn named(spec: &str, l: usize, role: &str) -> bool {
    spec.split(',').any(|s| {
        let (r, at) = s.split_once(':').unwrap_or((s, ""));
        (r == "all" || r == role) && at.split_once('-').is_none_or(|(a, b)| (a.parse().unwrap_or(0)..=b.parse().unwrap_or(usize::MAX)).contains(&l))
    })
}

/// One score of `kld`.
fn kld(m: &mut CudaSsm, base: &str, variant: &str, chunks: std::ops::Range<usize>, chunk: usize) -> anyhow::Result<()> {
    let t0 = Instant::now();
    let (v, exact_last) = variant.split_once('@').map_or(Ok((variant, 0)), |(v, n)| n.parse().map(|n: usize| (v, n)))?;
    let (mode, exact) = v.split_once('+').unwrap_or((v, ""));
    let decode = match mode { "decode" => true, "prompt" => false, o => anyhow::bail!("{o}?") };
    m.set_wide(&|l, r| named(exact, l, r));
    let mut f = std::io::BufReader::with_capacity(1 << 20, std::fs::File::open(base)?);
    let mut head = [0u8; 20];
    f.read_exact(&mut head)?;
    anyhow::ensure!(&head[..8] == b"_logits_", "not a KL-divergence base");
    let [ctx, vocab, held] = [8, 12, 16].map(|i| u32::from_le_bytes(head[i..i + 4].try_into().unwrap()) as usize);
    anyhow::ensure!(vocab == m.vocab(), "the base has {vocab} tokens, the model {}", m.vocab());
    let mut b = vec![0u8; ctx * held * 4];
    f.read_exact(&mut b)?;
    let tokens: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let (half, size) = (ctx / 2, (vocab.next_multiple_of(2) + 4) * 2);
    let mut by = std::collections::BTreeMap::new();
    // the same by how far into the second half the row stands
    let mut far = [(0usize, 0.0f64, 0usize); 7];
    let (mut truth, mut ours) = (vec![0u8; size * (ctx - 1 - half)], Vec::new());
    std::io::Seek::seek_relative(&mut f, (truth.len() * chunks.start) as i64)?;
    for c in chunks.start..chunks.end.min(held) {
        let p = &tokens[c * ctx..][..ctx];
        ours.clear();
        let mut at = 0;
        while at < ctx - 1 {
            let turn = ctx - 1 - exact_last.min(ctx - 1);
            let stop = [half, turn].into_iter().filter(|s| at < *s).min().unwrap_or(ctx - 1);
            let end = (at + if decode && at >= half { chunk.min(16) } else { chunk }).min(stop);
            if exact_last > 0 { let now = at >= turn; m.set_wide(&|l, r| now || named(exact, l, r)); }
            m.prompt_logits(&p[at..end], at, &|r| at + r >= half, &mut |_, l| { ours.push(l.to_vec()); Ok(()) })?;
            at = end;
        }
        f.read_exact(&mut truth)?;
        let score = |d: usize| {
            let (row, l) = (&truth[d * size..][..size], &ours[d]);
            let word = |i: usize| f32::from_le_bytes(row[4 * i..][..4].try_into().unwrap());
            let (scale, low, next) = (word(0), word(1), p[half + d + 1] as usize);
            let mx = l.iter().fold(f32::MIN, |a, b| a.max(*b));
            let z = l.iter().map(|x| ((x - mx) as f64).exp()).sum::<f64>().ln() as f32 + mx;
            let (mut kl, mut top, mut loss) = (0.0f64, (0, f32::MIN), 0.0);
            for (i, (w, x)) in row[8..].chunks_exact(2).zip(l).enumerate() {
                let v = scale * u16::from_le_bytes([w[0], w[1]]) as f32 + low;
                if v > top.1 { top = (i, v); }
                if i == next { loss = -v as f64; }
                if v > -16.0 { kl += v.exp() as f64 * (v - (x - z)) as f64; }
            }
            [kl, (top.0 == first(l)) as u8 as f64, loss, (z - l[next]) as f64 - loss]
        };
        let all: Vec<[f64; 4]> = std::thread::scope(|s| {
            let ts: Vec<_> = (0..ours.len()).step_by(16).map(|a| { let (score, n) = (&score, ours.len()); s.spawn(move || (a..(a + 16).min(n)).map(score).collect::<Vec<_>>()) }).collect();
            ts.into_iter().flat_map(|t| t.join().expect("a scoring thread")).collect()
        });
        let e = by.entry(c as u32).or_insert((0.0, [0.0; 4]));
        for (d, v) in all.iter().enumerate() {
            e.0 += 1.0;
            for (s, v) in e.1.iter_mut().zip(v) { *s += v; }
            let q = &mut far[[1, 4, 16, 64, 128, 192].iter().filter(|e| d >= **e).count()];
            *q = (q.0 + 1, q.1 + v[0], q.2 + v[1] as usize);
        }
    }
    let [k, s, l, d] = [0, 1, 2, 3].map(|i| mean(&by, i));
    println!("{variant}: {} rows in {} chunks | KLD {:.4} +- {:.4} | same first {:.2} +- {:.2} % | PPL {:.4}, the base's {:.4}, loss {:+.4} +- {:.4} | {:.0} s",
        by.values().map(|v| v.0).sum::<f64>(), by.len(), k.0, k.1, 100.0 * s.0, 100.0 * s.1, (l.0 + d.0).exp(), l.0.exp(), d.0, d.1, t0.elapsed().as_secs_f64());
    println!("  rows 0, 1-3, 4-15, 16-63, 64-127, 128-191, 192-254:{}",
        far.map(|(n, k, s)| format!(" {:.4} {:.1} %", k / n.max(1) as f64, 100.0 * s as f64 / n.max(1) as f64)).join(","));
    // KLD of each chunk, for differences between two runs
    println!("  by chunk:{}", by.values().map(|v| format!(" {:.4}", v.1[0] / v.0)).collect::<String>());
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|a| a == "compare") {
        for b in &args[2..] { compare(&args[1], b)?; }
        return Ok(());
    }
    let mut opt = |name: &str| args.iter().position(|a| a == name).map(|i| { let v = args[i + 1].clone(); args.drain(i..i + 2); v });
    let chunk: usize = opt("--chunk").map_or(Ok(4096), |v| v.parse())?;
    let context: usize = opt("--context").map_or(Ok(8192), |v| v.parse())?;
    let exact = opt("--exact").unwrap_or_default();
    let exact_last: usize = opt("--exact-last").map_or(Ok(0), |v| v.parse())?;
    let last: usize = opt("--last").map_or(Ok(usize::MAX), |v| v.parse())?;
    let num = |i: usize, d: usize| args.get(i).map_or(Ok(d), |v| v.parse::<usize>());
    let mut g = Gguf::open(&args[0])?;
    let (arch, bpe) = (g.arch(), Bpe::from_gguf(&g));
    let t0 = Instant::now();
    let mut m = CudaSsm::load_with(&mut g, CudaSsmOpts { context, chunk, ..Default::default() })?;
    m.set_wide(&|l, r| named(&exact, l, r));
    let (free, total) = m.gpu().mem_info()?;
    println!("loaded in {:.1} s, {} of {} MiB free", t0.elapsed().as_secs_f64(), free >> 20, total >> 20);
    let ids = |t: &str| -> Vec<u32> { bpe.encode(t).into_iter().map(|v| v as u32).collect() };
    let text = |t: &[usize]| String::from_utf8_lossy(&t.iter().flat_map(|&t| bpe.decode_bytes(t)).collect::<Vec<u8>>()).into_owned();
    match args[1].as_str() {
        "show" => {
            let p = ids(&ojas_tokenize::chat_template(&arch, &std::fs::read_to_string(&args[2])?));
            m.prefill(&p[..p.len() - 1], 0);
            let (mut t, mut out) = (p[p.len() - 1], Vec::new());
            for i in 0..num(3, 64)? { t = m.forward_id(t, p.len() - 1 + i); out.push(t as usize); }
            println!("{} prompt rows\n{}", p.len(), text(&out));
        }
        "replies" => {
            let eos = ids(ojas_tokenize::chat_eos(&arch));
            let mut chats = Vec::new();
            for q in std::fs::read_to_string(&args[2])?.lines().filter(|l| !l.trim().is_empty()) {
                let chat = ojas_tokenize::chat_template(&arch, q);
                let p = ids(&chat);
                m.prefill(&p[..p.len() - 1], 0);
                let (mut t, mut out) = (p[p.len() - 1], Vec::new());
                for i in 0..num(4, 256)? { t = m.forward_id(t, p.len() - 1 + i); if eos == [t] { break; } out.push(t as usize); }
                chats.push(format!("{chat}{}", text(&out)));
            }
            std::fs::write(&args[3], chats.join("\n=====\n"))?;
        }
        "speed" => {
            let p = ids(&std::fs::read_to_string(&args[2])?);
            let n = num(3, 4096)?;
            anyhow::ensure!(p.len() >= n, "the text has {} tokens", p.len());
            for r in 0..6 {
                let t = Instant::now();
                m.prefill(&p[..n - 1], 0);
                let mut c = m.forward_id(p[n - 1], n - 1);
                let first = t.elapsed().as_secs_f64();
                let t = Instant::now();
                for i in 0..128 { c = m.forward_id(c, n + i); }
                let plain = 128.0 / t.elapsed().as_secs_f64();
                // each verify stands at the place the one before left the state, as if all rows were right
                let (mut v, rounds) = (0.0, 32);
                for i in 0..rounds + 1 {
                    let t = Instant::now();
                    m.verify_ids(&p[8 * i..][..8], n + 128 + 8 * i)?;
                    if i > 0 { v += t.elapsed().as_secs_f64(); }
                }
                println!("run {r}: first token of {n} rows {:.1} ms ({:.0} tok/s), plain decode {plain:.1} tok/s, 8-row verify {:.2} ms", 1e3 * first, n as f64 / first, 1e3 * v / rounds as f64);
            }
        }
        "widths" => {
            // milliseconds of a verify by its rows, up to the sixteen a block drafter needs
            m.allow_wide_rows()?;
            let p = ids(&std::fs::read_to_string(&args[2])?);
            let n = num(3, 1024)?;
            for _ in 0..2 {
                m.prefill(&p[..n], 0);
                let mut pos = n;
                let mut line = String::new();
                for w in [1, 2, 4, 8, 9, 12, 16] {
                    let (mut best, mut all) = (f64::MAX, 0.0);
                    for i in 0..13 {
                        let t = Instant::now();
                        if w == 1 { m.forward_id(p[pos], pos); } else { m.verify_ids(&p[pos..pos + w], pos)?; }
                        let s = 1e3 * t.elapsed().as_secs_f64();
                        if i > 0 { best = best.min(s); all += s; }
                        pos += w;
                    }
                    line += &format!("  {w}: {best:.2} {:.2}", all / 12.0);
                }
                println!("rows: best and mean ms{line}");
            }
        }
        "profile" => {
            let p = ids(&std::fs::read_to_string(&args[2])?);
            let n = num(3, 4096)?;
            m.prefill(&p[..n], 0);
            m.step_logits(p[n], n)?;
            m.verify_ids(&p[n..n + 8], n + 1)?;
            m.profile().enable(true);
            m.prefill(&p[..n], 0);
            m.profile().report(m.gpu(), "prefill");
            for i in 0..32 { m.step_logits(p[n + i], n + i)?; }
            m.profile().report(m.gpu(), "32 one-token steps");
            m.profile().enable(false);
            m.allow_wide_rows()?;
            let mut pos = n + 32;
            for w in [8, 9, 16] {
                m.verify_ids(&p[pos..pos + w], pos)?;
                m.profile().enable(true);
                for _ in 0..16 { pos += w; m.verify_ids(&p[pos..pos + w], pos)?; }
                m.profile().report(m.gpu(), &format!("16 verifies of {w} rows"));
                m.profile().enable(false);
                pos += w;
            }
        }
        "score" => {
            let all = std::fs::read_to_string(&args[3])?;
            let (windows, rows, every) = (num(4, 40)?, num(5, 1024)?, num(6, 8)?);
            let windows: Vec<Vec<u32>> = if all.contains("\n=====\n") {
                all.split("\n=====\n").take(windows).map(|t| ids(t).into_iter().take(rows + 1).collect()).collect()
            } else {
                let p = ids(&all);
                anyhow::ensure!(p.len() > rows + 1, "the text has {} tokens", p.len());
                (0..windows).map(|w| p[w * (p.len() - rows - 1) / windows.max(2)..][..rows + 1].to_vec()).collect()
            };
            let mut f = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(&args[2])?);
            for v in [m.vocab() as u32, 0] { f.write_all(&v.to_le_bytes())?; }
            for (w, p) in windows.iter().enumerate() {
                let n = p.len() - 1;
                let mut at = 0;
                while at < n {
                    let turn = n.saturating_sub(exact_last);
                    let end = (at + chunk).min(if at < turn { turn } else { n });
                    if exact_last > 0 { let now = at >= turn; m.set_wide(&|l, r| now || named(&exact, l, r)); }
                    m.prompt_logits(&p[at..end], at, &|r| (at + r) % every == every - 1 && at + r >= n.saturating_sub(last), &mut |r, l| {
                        for v in [w as u32, p[at + r + 1]] { f.write_all(&v.to_le_bytes())?; }
                        Ok(f.write_all(&l.iter().flat_map(|v| half::f16::from_f32(*v).to_le_bytes()).collect::<Vec<u8>>())?)
                    })?;
                    at = end;
                }
            }
            f.flush()?;
            println!("{} windows in {:.1} s", windows.len(), t0.elapsed().as_secs_f64());
        }
        "kld" => for v in args[3].split('/') { kld(&mut m, &args[2], v, num(5, 0)?..num(4, 100)?, chunk)?; },
        other => anyhow::bail!("{other}?"),
    }
    Ok(())
}
