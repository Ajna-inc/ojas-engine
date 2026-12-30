//! `ojas tts-llm` — text to speech with the audio-token language models (Veena, Svara-TTS): the
//! model writes the speech as codec tokens, the SNAC decoder turns them into a 24 kHz WAV, in
//! pieces as they are written so the first audio comes early. The prompt and token layout of each
//! model is described in `docs/TTS_INDIC_MIO.md`.

use crate::flags::RunOpts;
use crate::speech_dev::{load_lm, quant_named, Dev, MimiDev, SnacDev};
use anyhow::{bail, ensure, Context, Result};
use ojas_cpu::tts_lm::{AudioLm, Quant, Sampling};
use ojas_tokenize::Bpe;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub(crate) const SOS: usize = 128257;
const EOS: usize = 128258;
const SOH: usize = 128259;
const EOH: usize = 128260;
const SOA: usize = 128261;
const EOA: usize = 128262;
const EOT: usize = 128009;
const BOS: usize = 128000;
pub(crate) const RUMIK_BOS: usize = 2;
pub(crate) const AUDIO_BASE: usize = 128266;
pub(crate) const BOOK: usize = 4096;
/// Samples of audio in one frame of seven tokens (the coarsest level steps 4 times 512 samples).
const FRAME_SAMPLES: usize = 2048;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind {
    Veena,
    Svara,
    /// Rumik-OSS-1 (CC BY-NC 4.0, non-commercial): Cohere-style blocks writing eight Mimi codebooks per frame.
    Rumik,
}

/// The prompt ids and the rules around them for one model.
pub struct Prompter {
    pub kind: Kind,
    bpe: Bpe,
    added: Vec<(String, usize)>,
}

impl Prompter {
    pub fn load(dir: &Path) -> Result<Prompter> {
        let text = std::fs::read_to_string(dir.join("tokenizer.json")).context("tokenizer.json")?;
        let v: serde_json::Value = serde_json::from_str(&text)?;
        let vocab = v["model"]["vocab"].as_object().context("tokenizer vocabulary")?;
        let mut tokens = vec![String::new(); vocab.len()];
        for (t, id) in vocab {
            let i = id.as_u64().context("token id")? as usize;
            ensure!(i < tokens.len(), "token id {i} outside the vocabulary");
            tokens[i] = t.clone();
        }
        let merges: Vec<(String, String)> = v["model"]["merges"]
            .as_array()
            .context("merges")?
            .iter()
            .map(|m| match m {
                serde_json::Value::Array(p) => Ok((p[0].as_str().unwrap_or("").to_string(), p[1].as_str().unwrap_or("").to_string())),
                serde_json::Value::String(s) => s.split_once(' ').map(|(a, b)| (a.to_string(), b.to_string())).context("merge"),
                _ => bail!("merge entry"),
            })
            .collect::<Result<_>>()?;
        let mut added: Vec<(String, usize)> = v["added_tokens"]
            .as_array()
            .context("added tokens")?
            .iter()
            .filter_map(|a| Some((a["content"].as_str()?.to_string(), a["id"].as_u64()? as usize)))
            .collect();
        added.sort_by_key(|(s, _)| std::cmp::Reverse(s.len()));
        let rumik = std::fs::read_to_string(dir.join("config.json")).ok().and_then(|c| serde_json::from_str::<serde_json::Value>(&c).ok()).is_some_and(|c| c["model_type"].as_str() == Some("rumik_oss"));
        let kind = if rumik {
            Kind::Rumik
        } else if added.iter().any(|(s, _)| s.starts_with("<spk_")) {
            Kind::Veena
        } else {
            Kind::Svara
        };
        let pre = if rumik { "cohere" } else { "llama-bpe" };
        Ok(Prompter { kind, bpe: Bpe::byte_level(tokens, &merges, pre), added })
    }

    pub fn id_of(&self, s: &str) -> Option<usize> {
        self.added.iter().find(|(c, _)| c == s).map(|(_, i)| *i)
    }

    /// Text to ids, added tokens in the text taken whole.
    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut out = vec![];
        let mut rest = text;
        'outer: while !rest.is_empty() {
            let mut best: Option<(usize, usize, usize)> = None; // (at, len, id)
            for (s, id) in &self.added {
                if let Some(at) = rest.find(s.as_str()) {
                    if best.is_none_or(|(b, l, _)| at < b || (at == b && s.len() > l)) {
                        best = Some((at, s.len(), *id));
                    }
                }
            }
            match best {
                Some((at, len, id)) => {
                    if at > 0 {
                        out.extend(self.bpe.encode(&rest[..at]));
                    }
                    out.push(id);
                    rest = &rest[at + len..];
                    continue 'outer;
                }
                None => {
                    out.extend(self.bpe.encode(rest));
                    break;
                }
            }
        }
        out
    }

    /// The ids that start generation.
    pub fn prompt(&self, text: &str, speaker: &str) -> Result<Vec<usize>> {
        match self.kind {
            Kind::Veena => {
                let spk = self.id_of(&format!("<spk_{speaker}>")).with_context(|| format!("unknown speaker {speaker:?} (kavya, agastya, maitri, vinaya, ...)"))?;
                let mut ids = vec![SOH, spk];
                ids.extend(self.encode(&format!(" {text}")));
                ids.extend([EOH, SOA, SOS]);
                Ok(ids)
            }
            Kind::Rumik => {
                // [BOS] <text>Speaker: text <audio>; the description and inline tags are part of the text
                let mut ids = vec![RUMIK_BOS];
                ids.extend(self.encode(&format!("<text>{speaker}: {text}<audio>")));
                Ok(ids)
            }
            Kind::Svara => {
                let audio = self.id_of("<|audio|>").context("<|audio|> token")?;
                let mut ids = vec![BOS, SOH, audio];
                ids.extend(self.encode(&format!("{speaker}: {text}")));
                ids.extend([EOH, EOT, SOA, SOS]);
                Ok(ids)
            }
        }
    }
}

/// The most tokens Veena may write for a text of `chars` characters: 1.3 frames a character with the room of at
/// least 16 frames, so a one-word input is not cut off, and 2800 tokens (400 frames, 33 s) at the most, so a text
/// of 40 to 80 words is spoken to its end.
pub(crate) fn veena_max_tokens(chars: usize) -> usize {
    (((chars as f64 * 1.3) as usize).max(16) * 7 + 21).min(2800)
}

/// Split generated speech tokens into the codec's three levels.
pub fn levels(tokens: &[usize]) -> Result<[Vec<i32>; 3]> {
    ensure!(tokens.len() % 7 == 0, "{} audio tokens is not a whole number of frames", tokens.len());
    let mut l: [Vec<i32>; 3] = [vec![], vec![], vec![]];
    for f in tokens.chunks(7) {
        let c = |i: usize| -> Result<i32> {
            let v = f[i].checked_sub(AUDIO_BASE + i * BOOK).filter(|&v| v < BOOK).with_context(|| format!("token {} is not a code of slot {i}", f[i]))?;
            Ok(v as i32)
        };
        l[0].push(c(0)?);
        l[1].extend([c(1)?, c(4)?]);
        l[2].extend([c(2)?, c(3)?, c(5)?, c(6)?]);
    }
    Ok(l)
}

fn rss_peak_mb() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("VmHWM:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok()))
        .map_or(0.0, |kb| kb / 1024.0)
}

/// What one streamed utterance took.
pub struct StreamStats {
    pub prefill: f64,
    pub tokens: usize,
    pub first_audio: Option<f64>,
    /// True when the caller stopped it (the cancel flag, or the sink returning false).
    pub stopped: bool,
}

/// Speak `ids`: generate the audio tokens and hand the waveform to `sink` in pieces, the first
/// after `chunk0` frames and later ones every `chunk` frames, each decoded with `left` frames of
/// context before and `right` after. `cancel` is read after every token and `sink` returning
/// false also ends the run, so a stop takes effect within one token step and one decode.
#[allow(clippy::too_many_arguments)]
pub fn stream_speech(
    llm: &mut dyn AudioLm,
    snac: &dyn SnacDev,
    ids: &[usize],
    sp: &Sampling,
    max_new: usize,
    frames_cfg: (usize, usize, usize, usize),
    cancel: &std::sync::atomic::AtomicBool,
    sink: &mut dyn FnMut(&[f32]) -> bool,
) -> Result<StreamStats> {
    use std::sync::atomic::Ordering;
    let (chunk0, chunk, left, right) = frames_cfg;
    let t1 = Instant::now();
    llm.prefill(ids, sp)?;
    let prefill = t1.elapsed().as_secs_f64();
    probe_mark("veena");
    let mut toks: Vec<usize> = vec![];
    let (mut emitted, mut first, mut n_tok, mut stopped) = (0usize, None, 0usize, false);
    // frames [emitted, upto) are final; decode from `emitted - left` to `end`
    let mut decode = |emitted: usize, upto: usize, end: usize, toks: &[usize]| -> Result<bool> {
        let a = emitted.saturating_sub(left);
        let lv = levels(&toks[a * 7..end * 7])?;
        let pcm = snac.decode(&lv, u64::from(sp.seed), a)?;
        Ok(sink(&pcm[(emitted - a) * FRAME_SAMPLES..(upto - a) * FRAME_SAMPLES]))
    };
    loop {
        if cancel.load(Ordering::Relaxed) {
            stopped = true;
            break;
        }
        let tok = probe_step(&mut *llm, sp)? as usize;
        n_tok += 1;
        let end = tok == EOS || tok == EOA || n_tok >= max_new;
        if (AUDIO_BASE..AUDIO_BASE + 7 * BOOK).contains(&tok) {
            toks.push(tok);
        }
        let frames = toks.len() / 7;
        let c = if emitted == 0 { chunk0 } else { chunk };
        if !end && frames >= emitted + c + right {
            let keep = decode(emitted, emitted + c, emitted + c + right, &toks)?;
            emitted += c;
            first.get_or_insert(t1.elapsed().as_secs_f64());
            if !keep {
                stopped = true;
                break;
            }
        }
        if end {
            break;
        }
    }
    let frames = toks.len() / 7;
    if !stopped && frames > emitted {
        decode(emitted, frames, frames, &toks)?;
        first.get_or_insert(t1.elapsed().as_secs_f64());
    }
    Ok(StreamStats { prefill, tokens: n_tok, first_audio: first, stopped })
}


/// `OJAS_TTS_DUMP=file`: every step is a plain one that appends a JSON line (token, entropy, the best
/// candidates and their probabilities) to the file, for measuring how predictable the tokens are.
static PROBE: std::sync::Mutex<Option<std::fs::File>> = std::sync::Mutex::new(None);

pub(crate) fn probe_open(path: &str) -> Result<()> {
    *PROBE.lock().unwrap() = Some(std::fs::File::create(path).with_context(|| path.to_string())?);
    Ok(())
}

pub(crate) fn probe_mark(label: &str) {
    use std::io::Write;
    if let Some(f) = PROBE.lock().unwrap().as_mut() {
        let _ = writeln!(f, "{}", serde_json::json!({"start": label}));
    }
}

pub(crate) fn probe_step(llm: &mut dyn AudioLm, sp: &Sampling) -> Result<i32> {
    use std::io::Write;
    let mut g = PROBE.lock().unwrap();
    let Some(f) = g.as_mut() else { return llm.step(sp) };
    let (tok, ent, top) = llm.step_probe(sp, 16)?;
    let t: Vec<_> = top.iter().map(|(i, p)| serde_json::json!([i, (*p * 1e6).round() / 1e6])).collect();
    writeln!(f, "{}", serde_json::json!({"t": tok, "h": (ent * 1e4).round() / 1e4, "top": t}))?;
    Ok(tok)
}

/// One utterance to speak: the batch file's lines, or the command line.
pub(crate) struct Job {
    pub(crate) id: String,
    pub(crate) text: String,
    pub(crate) seed: u32,
    pub(crate) voice: Option<String>,
    pub(crate) lang: Option<String>,
}

pub(crate) fn jobs_from(text: Option<&str>, opts: &RunOpts) -> Result<Vec<Job>> {
    if let Some(f) = &opts.batch {
        let body = std::fs::read_to_string(f).with_context(|| f.clone())?;
        let mut jobs = vec![];
        for (n, line) in body.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
            let v: serde_json::Value = serde_json::from_str(line).with_context(|| format!("{f}:{}", n + 1))?;
            let get = |k: &str| v[k].as_str().map(String::from);
            jobs.push(Job {
                id: get("id").unwrap_or_else(|| format!("job{n}")),
                text: get("text").with_context(|| format!("{f}:{}: no text", n + 1))?,
                seed: v["seed"].as_u64().map_or(opts.tts_seed, |s| s as u32),
                voice: get("voice").or_else(|| opts.voice.clone()),
                lang: get("lang").or_else(|| opts.tts_lang.clone()),
            });
        }
        return Ok(jobs);
    }
    let text = match (text, &opts.prompt_file) {
        (Some(t), _) => t.to_string(),
        (None, Some(f)) => std::fs::read_to_string(f).with_context(|| f.clone())?,
        (None, None) => bail!("usage: ojas tts-llm <model dir> <text> [--voice NAME] [--lang LANGUAGE] [--snac DIR] [--tts-quant bf16|int8|int4|int4e] [--tts-weights FILE] [--batch JOBS.jsonl] [--out FILE.wav]"),
    };
    Ok(vec![Job { id: "tts".into(), text, seed: opts.tts_seed, voice: opts.voice.clone(), lang: opts.tts_lang.clone() }])
}

pub(crate) enum Codec {
    Snac(Box<dyn SnacDev>),
    Mimi(Box<dyn MimiDev>, crate::tts_rumik::Layout),
}

/// The SNAC decoder on `dev`.
pub(crate) fn load_snac(dev: Dev, dir: &Path) -> Result<Box<dyn SnacDev>> {
    match dev {
        Dev::Cpu => Ok(Box::new(ojas_cpu::snac::Snac::load(dir).with_context(|| format!("the SNAC codec in {}", dir.display()))?)),
        #[cfg(feature = "cuda")]
        Dev::Cuda => Ok(Box::new(ojas_cuda::snac::CudaSnac::new(dir).with_context(|| format!("the SNAC codec in {}", dir.display()))?)),
    }
}

/// The Mimi decoder on `dev` with `quantizers` codebooks.
pub(crate) fn load_mimi(dev: Dev, dir: &Path, quantizers: usize) -> Result<Box<dyn MimiDev>> {
    match dev {
        Dev::Cpu => Ok(Box::new(ojas_cpu::mimi::Mimi::load(dir, Some(quantizers)).with_context(|| format!("the Mimi codec in {}", dir.display()))?)),
        #[cfg(feature = "cuda")]
        Dev::Cuda => Ok(Box::new(ojas_cuda::mimi::CudaMimi::new(dir, Some(quantizers)).with_context(|| format!("the Mimi codec in {}", dir.display()))?)),
    }
}

pub fn tts_llm(dir: &str, text: Option<&str>, opts: &RunOpts) -> Result<()> {
    if crate::tts_mio::is_mio(Path::new(dir)) {
        return crate::tts_mio::run(dir, text, opts);
    }
    let dir = Path::new(dir);
    let jobs = jobs_from(text, opts)?;
    ensure!(!jobs.is_empty(), "no jobs");
    let t0 = Instant::now();
    let pr = Prompter::load(dir)?;
    let (def_t, def_p, def_r) = match pr.kind {
        Kind::Veena => (0.4, 0.9, 1.05),
        Kind::Svara => (0.75, 0.9, 1.1),
        Kind::Rumik => (0.8, 1.0, 1.0),
    };
    let max_new_for = |text: &str| {
        opts.tts_max_tokens.unwrap_or(match pr.kind {
            Kind::Veena => veena_max_tokens(text.chars().count()),
            Kind::Svara | Kind::Rumik => 2048,
        })
    };
    let speaker_for = |j: &Job| match (pr.kind, &j.lang, &j.voice) {
        (Kind::Rumik, _, v) => crate::tts_rumik::speaker_name(v.as_deref()),
        (Kind::Veena, _, v) => v.clone().unwrap_or_else(|| "kavya".into()),
        (Kind::Svara, Some(l), Some(v)) => format!("{l} ({v})"),
        (Kind::Svara, None, Some(v)) => v.clone(),
        (Kind::Svara, Some(l), None) => format!("{l} (Female)"),
        (Kind::Svara, None, None) => "Hindi (Female)".into(),
    };
    let mut prepared = vec![];
    for j in &jobs {
        let ids = pr.prompt(&j.text, &speaker_for(j))?;
        // the cache of the Rumik model is not trimmed, so a context stays within its 4096-token window
        let max_new = if pr.kind == Kind::Rumik { max_new_for(&j.text).min(4096usize.saturating_sub(ids.len() + 8)) } else { max_new_for(&j.text) };
        prepared.push((ids, max_new));
    }
    let maxlen = prepared.iter().map(|(i, m)| i.len() + m + 8).max().unwrap_or(0);
    let dev = Dev::of(opts)?;
    // the card holds bfloat16 weights unless asked otherwise; the host holds 4-bit ones for the 3B models
    let default_quant = match (pr.kind, dev) {
        (Kind::Rumik, _) => Quant::Int8,
        (_, Dev::Cpu) => Quant::Int4,
        #[cfg(feature = "cuda")]
        (_, Dev::Cuda) => Quant::Bf16,
    };
    let quant = quant_named(opts, default_quant)?;
    let snac_dir: PathBuf = opts.snac.clone().map(PathBuf::from).unwrap_or_else(|| dir.parent().unwrap_or(dir).join("snac_24khz"));
    let (chunk0, chunk, left, right) = if pr.kind == Kind::Rumik {
        (1, 1, 0, 0)
    } else {
        let v: Vec<usize> = opts.tts_frames.as_deref().unwrap_or("1,4,8,2").split(',').filter_map(|x| x.trim().parse().ok()).collect();
        ensure!(v.len() == 4, "--tts-frames first,chunk,left,right (frames)");
        (v[0].max(1), v[1].max(1), v[2], v[3])
    };
    // Rumik: frames in the first piece and in later ones (the codec keeps its state, so pieces need no overlap)
    let rumik_frames = {
        let v: Vec<usize> = opts.tts_frames.as_deref().unwrap_or("2,6").split(',').filter_map(|x| x.trim().parse().ok()).collect();
        (v.first().copied().unwrap_or(2).max(1), v.get(1).copied().unwrap_or(6).max(1))
    };
    if opts.tts_weights.is_some() {
        ensure!(quant == Quant::Int4, "--tts-weights holds four-bit weights: use --tts-quant int4");
    }
    let (mut llm, codec) = if pr.kind == Kind::Rumik {
        let layout = crate::tts_rumik::Layout::load(dir)?;
        let (lo, rows) = layout.head();
        let mut llm = load_lm(dev, dir, quant, lo, rows, maxlen, None)?;
        llm.set_top_k(opts.tts_top_k.unwrap_or(30));
        // the codec: the folder bundled with the checkpoint unless `--snac` names another
        let codec_dir: PathBuf = opts.snac.clone().map(PathBuf::from).unwrap_or_else(|| dir.join("codec"));
        let mimi = load_mimi(dev, &codec_dir, layout.quantizers)?;
        (llm, Codec::Mimi(mimi, layout))
    } else {
        let llm = load_lm(dev, dir, quant, SOS, AUDIO_BASE + 7 * BOOK - SOS, maxlen, opts.tts_weights.as_deref().map(Path::new))?;
        (llm, Codec::Snac(load_snac(dev, &snac_dir)?))
    };
    let load = t0.elapsed().as_secs_f64();
    if let Ok(p) = std::env::var("OJAS_TTS_DUMP") {
        probe_open(&p)?;
    }
    let rep = std::env::var("OJAS_TTS_REPEAT").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
    let batch = opts.batch.is_some();
    let out_dir = opts.out.clone().unwrap_or_else(|| if batch { "tts-out".into() } else { "tts.wav".into() });
    if batch {
        std::fs::create_dir_all(&out_dir).with_context(|| out_dir.clone())?;
    }
    let qname = match quant {
        Quant::Bf16 => "bf16",
        Quant::Int8 => "int8",
        Quant::Int4 if opts.tts_weights.is_some() => "int4-calibrated",
        Quant::Int4 => "int4",
        Quant::Int4Edges => "int4e",
    };
    if let Ok(ex) = std::env::var("OJAS_TTS_EXIT_PROBE") {
        // diagnostic: acceptance of a draft drawn from the first N layers, over the first jobs
        let exits: Vec<usize> = ex.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        for (job, (ids, _)) in jobs.iter().zip(&prepared).take(4) {
            let sp = Sampling { temp: opts.tts_temp.unwrap_or(def_t), top_p: opts.tts_top_p.unwrap_or(def_p), rep: opts.tts_rep.unwrap_or(def_r), seed: job.seed };
            let a = llm.exit_overlap(ids, 200, &exits, &sp)?;
            println!("{}", serde_json::json!({"id": job.id, "exits": exits, "accept": a}));
        }
        return Ok(());
    }
    for (job, (ids, max_new)) in jobs.iter().zip(&prepared) {
        let sp = Sampling { temp: opts.tts_temp.unwrap_or(def_t), top_p: opts.tts_top_p.unwrap_or(def_p), rep: opts.tts_rep.unwrap_or(def_r), seed: job.seed };
        let mut results = vec![];
        let mut audio: Vec<f32> = vec![];
        let mut last: Option<StreamStats> = None;
        for run in 0..=rep {
            let t1 = Instant::now();
            // OJAS_TTS_CANCEL_AT_MS=n raises the stop flag n ms into each run, to time how fast a stop lands.
            let never = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let raised: std::sync::Arc<std::sync::Mutex<Option<Instant>>> = Default::default();
            if let Some(ms) = std::env::var("OJAS_TTS_CANCEL_AT_MS").ok().and_then(|v| v.parse::<u64>().ok()) {
                let (flag, at) = (never.clone(), raised.clone());
                std::thread::spawn(move || {
                    std::thread::sleep(std::time::Duration::from_millis(ms));
                    *at.lock().unwrap() = Some(Instant::now());
                    flag.store(true, std::sync::atomic::Ordering::Relaxed);
                });
            }
            audio = vec![];
            let mut take = |pcm: &[f32]| {
                audio.extend_from_slice(pcm);
                true
            };
            let st = match &codec {
                Codec::Snac(snac) => stream_speech(&mut *llm, &**snac, ids, &sp, *max_new, (chunk0, chunk, left, right), &never, &mut take)?,
                Codec::Mimi(mimi, layout) => crate::tts_rumik::stream_rumik(&mut *llm, &**mimi, *layout, ids, &sp, *max_new, rumik_frames, &never, &mut take)?,
            };
            if st.stopped {
                if let Some(at) = *raised.lock().unwrap() {
                    eprintln!("stopped {:.1} ms after the stop was raised, after {} tokens and {:.2} s of audio sent", at.elapsed().as_secs_f64() * 1e3, st.tokens, audio.len() as f64 / 24000.0);
                }
            }
            let total = t1.elapsed().as_secs_f64();
            let secs = audio.len() as f64 / 24000.0;
            results.push((total, st.first_audio.unwrap_or(total), st.prefill, st.tokens, secs));
            if run == rep && !batch {
                eprintln!(
                    "tts-llm {:?} {qname} on {}: {} prompt tokens, {} generated, {secs:.2} s of audio in {total:.3} s ({:.2}x real time, {:.1} tokens/s), prefill {:.0} ms, first audio {:.0} ms, load {load:.1} s, host peak {:.0} MB",
                    pr.kind, dev.name(), ids.len(), st.tokens, secs / total, st.tokens as f64 / total, st.prefill * 1e3, st.first_audio.unwrap_or(total) * 1e3, rss_peak_mb()
                );
            }
            last = Some(st);
        }
        if rep > 0 && !batch {
            let mut warm: Vec<_> = results[1..].to_vec();
            warm.sort_by(|a, b| a.0.total_cmp(&b.0));
            let m = warm[warm.len() / 2];
            eprintln!("tts-llm warm median of {rep}: total {:.3} s, first audio {:.0} ms, prefill {:.0} ms, {:.2} s audio, {:.2}x real time, {:.1} tokens/s", m.0, m.1 * 1e3, m.2 * 1e3, m.4, m.4 / m.0, m.3 as f64 / m.0);
        }
        let path = if batch { format!("{out_dir}/{}.wav", job.id) } else { out_dir.clone() };
        std::fs::write(&path, crate::tts::wav_bytes(&audio)).with_context(|| path.clone())?;
        if batch {
            let st = last.as_ref().expect("one run");
            let (total, first, _, n_tok, secs) = *results.last().expect("one run");
            println!(
                "{}",
                serde_json::json!({"id": job.id, "seed": job.seed, "quant": qname, "wav": path, "audio_s": secs, "tokens": n_tok, "max_tokens": max_new, "hit_max": n_tok >= *max_new,
                    "prompt_tokens": ids.len(), "total_s": total, "first_audio_s": first, "prefill_s": st.prefill})
            );
        } else {
            eprintln!("-> {path}");
        }
    }
    Ok(())
}


#[cfg(test)]
mod rumik_tests {
    use super::*;

    /// The Rumik prompt ids against the model's own tokenizer (`tok_gold.json`: texts and their ids, made with the
    /// `tokenizers` package). Set `OJAS_RUMIK_DIR` and `OJAS_TOK_GOLDEN`; otherwise the test returns.
    #[test]
    fn rumik_prompts_tokenise_like_the_reference() {
        let (Ok(dir), Ok(gold)) = (std::env::var("OJAS_RUMIK_DIR"), std::env::var("OJAS_TOK_GOLDEN")) else { return };
        let pr = Prompter::load(Path::new(&dir)).unwrap();
        assert_eq!(pr.kind, Kind::Rumik);
        let cases: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(gold).unwrap()).unwrap();
        for c in &cases {
            let want: Vec<usize> = c["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
            let mut got = vec![RUMIK_BOS];
            got.extend(pr.encode(c["text"].as_str().unwrap()));
            assert_eq!(got, want, "{}", c["text"]);
        }
    }
}
