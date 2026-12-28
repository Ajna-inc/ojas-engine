//! Indic-Mio text to speech (`ojas tts-llm <indic-mio dir>`): a Qwen3 language model writes the speech as
//! content codes of the MioCodec 25 Hz / 24 kHz codec (one code per 40 ms, ids from `<|s_0|>`); the codec's
//! decoder, with a voice vector, turns them into 24 kHz samples in pieces as they arrive, so the first sound is
//! out after a few codes and a stop lands within one token step. Everything model-specific is in this file, in
//! `ojas-cuda`'s `miocodec` and in the checkpoint's `config.json` / `tokenizer.json`, so the model can be replaced.
//! Licences: the model is Apache-2.0, the codec MIT (see `docs/TTS_INDIC_MIO.md`).

use crate::flags::RunOpts;
use crate::speech_dev::{load_lm, quant_named, Dev, MioDev};
use crate::tts_llm::StreamStats;
use anyhow::{bail, ensure, Context, Result};
use ojas_cpu::miocodec::{builtin_voice, builtin_voice_names, parse_voice, GnMode, Joiner, Piece, Plan, VOICE_DIM};
use ojas_cpu::tts_lm::{AudioLm, Quant, Sampling};
use ojas_tokenize::Bpe;
use std::path::{Path, PathBuf};
use std::time::Instant;
use unicode_normalization::UnicodeNormalization;

/// The first audio code's id (`<|s_0|>`), the number of codes, and the ids that end the speech.
pub const AUDIO_BASE: usize = 151_669;
pub const CODES: usize = 12_800;
pub(crate) const IM_END: usize = 151_645;
const END_OF_TEXT: usize = 151_643;
/// Ids between the end token and the first audio code: the model never writes them.
const MASK: (usize, usize) = (IM_END + 1, AUDIO_BASE - 1);
pub const DEFAULT_VOICE: &str = "sample1";

/// Whether `dir` holds an Indic-Mio style checkpoint: Qwen3 blocks with the codec's code tokens appended.
pub fn is_mio(dir: &Path) -> bool {
    let Ok(text) = std::fs::read_to_string(dir.join("config.json")) else { return false };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else { return false };
    v["model_type"].as_str() == Some("qwen3") && v["vocab_size"].as_u64().is_some_and(|n| n as usize >= AUDIO_BASE + CODES) && dir.join("tokenizer.json").exists()
}

/// The prompt: the model's chat template with the text as the user turn.
pub struct Prompter {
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
            .filter(|(s, _)| s.starts_with("<|im_") || s == "<|endoftext|>")
            .collect();
        added.sort_by_key(|(s, _)| std::cmp::Reverse(s.len()));
        Ok(Prompter { bpe: Bpe::byte_level(tokens, &merges, "qwen2"), added })
    }

    fn id_of(&self, s: &str) -> Result<usize> {
        self.added.iter().find(|(c, _)| c == s).map(|(_, i)| *i).with_context(|| format!("{s} is not in the tokenizer"))
    }

    /// Text to ids after NFC normalisation (as the tokenizer's normaliser does), the chat markers taken whole.
    pub fn encode(&self, text: &str) -> Vec<usize> {
        let text: String = text.nfc().collect();
        let mut out = vec![];
        let mut rest = text.as_str();
        while !rest.is_empty() {
            let mut best: Option<(usize, usize, usize)> = None;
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
                }
                None => {
                    out.extend(self.bpe.encode(rest));
                    break;
                }
            }
        }
        out
    }

    /// `<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n`
    pub fn prompt(&self, text: &str) -> Result<Vec<usize>> {
        let (start, end) = (self.id_of("<|im_start|>")?, self.id_of("<|im_end|>")?);
        let mut ids = vec![start];
        ids.extend(self.encode("user\n"));
        ids.extend(self.encode(text));
        ids.push(end);
        ids.extend(self.encode("\n"));
        ids.push(start);
        ids.extend(self.encode("assistant\n"));
        Ok(ids)
    }
}

/// The voice named: a built-in one, or a file of 128 numbers.
pub fn voice_vector(name: Option<&str>) -> Result<Vec<f32>> {
    let name = name.unwrap_or(DEFAULT_VOICE);
    if let Some(v) = builtin_voice(name) {
        return Ok(v);
    }
    let p = Path::new(name);
    ensure!(p.is_file(), "voice {name:?}: not a built-in voice ({}) or a file of {VOICE_DIM} numbers", builtin_voice_names().join(", "));
    let text = std::fs::read_to_string(p).with_context(|| name.to_string())?;
    parse_voice(&text)
}

/// The codec folder: `--snac`, else `codec` inside the model folder, else the `codecs/miocodec-25hz-24khz` folder beside the
/// model's collection (`<dir>/../codecs`, `<dir>/../../codecs`).
pub fn codec_dir(dir: &Path, opts: &RunOpts) -> Result<PathBuf> {
    if let Some(c) = &opts.snac {
        return Ok(PathBuf::from(c));
    }
    let mut cands = vec![dir.join("codec")];
    for up in [dir.parent(), dir.parent().and_then(Path::parent)].into_iter().flatten() {
        cands.push(up.join("codecs").join("miocodec-25hz-24khz"));
    }
    cands.into_iter().find(|c| c.join("model.safetensors").exists()).context("the MioCodec folder (config.yaml, model.safetensors): give it with --snac")
}

/// The quantisation of `--tts-quant`: 16-bit weights on the card, 8-bit ones on the host.
pub fn quant_of(opts: &RunOpts, dev: Dev) -> Result<Quant> {
    quant_named(opts, if dev == Dev::Cpu { Quant::Int8 } else { Quant::Bf16 })
}

/// Weight of the primed group-norm statistics, in codes, when speech is streamed.
const DEFAULT_PRIOR: f32 = 25.0;

/// The model's card sampling: temperature 0.9, nucleus 0.9, no repetition penalty.
pub fn default_sampling(seed: u32) -> Sampling {
    Sampling { temp: 0.9, top_p: 0.9, rep: 1.0, seed }
}

/// The MioCodec decoder on `dev`.
pub(crate) fn load_codec(dev: Dev, dir: &Path) -> Result<Box<dyn MioDev>> {
    match dev {
        Dev::Cpu => Ok(Box::new(crate::speech_dev::HostMio { codec: ojas_cpu::miocodec::MioCodec::load(dir).with_context(|| format!("the MioCodec decoder in {}", dir.display()))?, voice: Default::default() })),
        #[cfg(feature = "cuda")]
        Dev::Cuda => Ok(Box::new(ojas_cuda::miocodec::CudaMio::new(dir).with_context(|| format!("the MioCodec decoder in {}", dir.display()))?)),
    }
}

/// The loaded model: language model, codec, and the voice in use.
pub struct Mio {
    pub pr: Prompter,
    pub llm: Box<dyn AudioLm>,
    pub codec: Box<dyn MioDev>,
    pub dev: Dev,
    pub plan: Plan,
    voice: Option<String>,
    pub max_new: usize,
    /// Hand audio over as it is made (pieces decoded with running group-norm statistics) rather than once, after the last
    /// code, decoded as one utterance with its own statistics, which is what the reference decoder does.
    pub live: bool,
    /// Weight, in codes, of the voice's primed statistics in the running estimate.
    pub prior: f32,
    /// The codes of the last utterance spoken.
    pub last_codes: Vec<u32>,
}

impl Mio {
    pub fn load(dir: &Path, opts: &RunOpts, maxlen: usize) -> Result<Mio> {
        let pr = Prompter::load(dir)?;
        let dev = Dev::of(opts)?;
        let quant = quant_of(opts, dev)?;
        let mut llm = load_lm(dev, dir, quant, IM_END, AUDIO_BASE + CODES - IM_END, maxlen, None)?;
        llm.set_mask(MASK.0, MASK.1);
        llm.set_top_k(opts.tts_top_k.unwrap_or(0));
        llm.set_exact_pick(true);
        let cdir = codec_dir(dir, opts)?;
        let codec = load_codec(dev, &cdir)?;
        let mut plan = Plan::default();
        if let Some(f) = &opts.tts_frames {
            let v: Vec<usize> = f.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            ensure!(v.len() == 4 || v.len() == 5, "--tts-frames first,chunk,left,right[,first_right] (codes)");
            plan = Plan { first: v[0].max(1), chunk: v[1].max(1), left: v[2], right: v[3], first_right: v.get(4).copied().unwrap_or(plan.first_right) };
        }
        Ok(Mio { pr, llm, codec, dev, plan, voice: None, max_new: opts.tts_max_tokens.unwrap_or(1024), live: opts.tts_stream, prior: opts.tts_gn_prior.unwrap_or(DEFAULT_PRIOR), last_codes: vec![] })
    }

    pub fn set_voice(&mut self, name: Option<&str>) -> Result<()> {
        let key = name.unwrap_or(DEFAULT_VOICE).to_string();
        if self.voice.as_deref() != Some(&key) {
            self.codec.set_voice(&voice_vector(Some(&key))?)?;
            self.voice = Some(key);
        }
        Ok(())
    }

    /// Speak `ids`: generate the codes and hand the waveform to `sink` (in pieces when `live`, else whole at the end); `cancel` is read before every token and
    /// `sink` returning false also ends the run.
    pub fn stream(&mut self, ids: &[usize], sp: &Sampling, max_new: usize, cancel: &std::sync::atomic::AtomicBool, sink: &mut dyn FnMut(&[f32]) -> bool) -> Result<StreamStats> {
        use std::sync::atomic::Ordering;
        let t1 = Instant::now();
        self.llm.prefill(ids, sp)?;
        let prefill = t1.elapsed().as_secs_f64();
        let (mut codes, mut joiner) = (Vec::<u32>::new(), Joiner::new(self.plan));
        let (mut first, mut n_tok, mut stopped) = (None, 0usize, false);
        self.codec.reset_running()?;
        let prior = self.prior;
        let running = |pc: &Piece| GnMode::Running { lo: pc.from - pc.a, hi: pc.to - pc.a, prior };
        let (mut t_lm, mut t_codec) = (0f64, 0f64);
        loop {
            if cancel.load(Ordering::Relaxed) {
                stopped = true;
                break;
            }
            let ts = Instant::now();
            let tok = self.llm.step(sp)? as usize;
            t_lm += ts.elapsed().as_secs_f64();
            n_tok += 1;
            let end = tok == IM_END || tok == END_OF_TEXT || n_tok >= max_new;
            if (AUDIO_BASE..AUDIO_BASE + CODES).contains(&tok) {
                codes.push((tok - AUDIO_BASE) as u32);
            }
            while self.live {
                let Some(pc) = joiner.next(codes.len(), false) else { break };
                let tc = Instant::now();
                let pcm = self.codec.decode_with(&codes[pc.a..pc.b], running(&pc))?;
                t_codec += tc.elapsed().as_secs_f64();
                let keep = sink(&joiner.push(pc, &pcm));
                first.get_or_insert(t1.elapsed().as_secs_f64());
                if !keep {
                    stopped = true;
                    break;
                }
            }
            if stopped || end {
                break;
            }
        }
        if !stopped && self.live {
            while let Some(pc) = joiner.next(codes.len(), true) {
                let pcm = self.codec.decode_with(&codes[pc.a..pc.b], running(&pc))?;
                sink(&joiner.push(pc, &pcm));
                first.get_or_insert(t1.elapsed().as_secs_f64());
            }
        } else if !stopped && !codes.is_empty() {
            let pcm = self.codec.decode_with(&codes, GnMode::Own)?;
            sink(&pcm);
            first = Some(t1.elapsed().as_secs_f64());
        }
        self.last_codes = codes;
        if std::env::var_os("OJAS_TTS_PROFILE").is_some() {
            eprintln!("profile: language model {:.0} ms for {n_tok} tokens ({:.1} ms each), codec {:.0} ms", t_lm * 1e3, t_lm * 1e3 / n_tok.max(1) as f64, t_codec * 1e3);
        }
        Ok(StreamStats { prefill, tokens: n_tok, first_audio: first, stopped })
    }

    /// Speak `text` in `voice`.
    pub fn speak(&mut self, text: &str, voice: Option<&str>, seed: u32, cancel: &std::sync::atomic::AtomicBool, sink: &mut dyn FnMut(&[f32]) -> bool) -> Result<StreamStats> {
        self.set_voice(voice)?;
        let ids = self.pr.prompt(text)?;
        let max_new = self.max_new.min(self.llm.maxlen().saturating_sub(ids.len() + 8));
        self.stream(&ids, &default_sampling(seed), max_new, cancel, sink)
    }
}

/// `ojas tts-llm <indic-mio dir> "text" [--voice NAME|FILE] [--out FILE.wav] [--batch JOBS.jsonl]`: the CLI of this model;
/// the batch and timing options are those of the other audio-token models.
pub fn run(dir: &str, text: Option<&str>, opts: &RunOpts) -> Result<()> {
    let dir = Path::new(dir);
    let jobs = crate::tts_llm::jobs_from(text, opts)?;
    let t0 = Instant::now();
    let pr = Prompter::load(dir)?;
    let max_new_cfg = opts.tts_max_tokens.unwrap_or(1024);
    let mut prepared = vec![];
    for j in &jobs {
        let ids = pr.prompt(&j.text)?;
        prepared.push((ids, max_new_cfg));
    }
    let maxlen = prepared.iter().map(|(i, m)| i.len() + m + 8).max().unwrap_or(0);
    let mut mio = Mio::load(dir, opts, maxlen)?;
    let load = t0.elapsed().as_secs_f64();
    let rep = std::env::var("OJAS_TTS_REPEAT").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
    let batch = opts.batch.is_some();
    let out_dir = opts.out.clone().unwrap_or_else(|| if batch { "tts-out".into() } else { "tts.wav".into() });
    if batch {
        std::fs::create_dir_all(&out_dir).with_context(|| out_dir.clone())?;
    }
    let qname = opts.tts_quant.clone().unwrap_or_else(|| if mio.dev == Dev::Cpu { "int8".into() } else { "bf16".into() });
    for (job, (ids, max_new)) in jobs.iter().zip(&prepared) {
        mio.set_voice(job.voice.as_deref().or(opts.voice.as_deref()))?;
        let mut sp = default_sampling(job.seed);
        sp.temp = opts.tts_temp.unwrap_or(sp.temp);
        sp.top_p = opts.tts_top_p.unwrap_or(sp.top_p);
        sp.rep = opts.tts_rep.unwrap_or(sp.rep);
        let mut results = vec![];
        let mut audio: Vec<f32> = vec![];
        let mut last: Option<StreamStats> = None;
        for run in 0..=rep {
            let t1 = Instant::now();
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
            let st = mio.stream(ids, &sp, *max_new, &never, &mut take)?;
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
                    "tts-llm Indic-Mio {qname} on {}: {} prompt tokens, {} generated, {secs:.2} s of audio in {total:.3} s ({:.2}x real time, {:.1} tokens/s), prefill {:.0} ms, first audio {:.0} ms, load {load:.1} s",
                    mio.dev.name(), ids.len(), st.tokens, secs / total, st.tokens as f64 / total, st.prefill * 1e3, st.first_audio.unwrap_or(total) * 1e3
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
        if let Ok(d) = std::env::var("OJAS_TTS_DUMP_CODES") {
            // the codes of each utterance as {"codes": [...]}, for comparing token statistics with another implementation
            std::fs::create_dir_all(&d).with_context(|| d.clone())?;
            std::fs::write(format!("{d}/{}.json", job.id), serde_json::json!({"id": job.id, "seed": job.seed, "codes": mio.last_codes}).to_string()).with_context(|| d.clone())?;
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
mod tests {
    use super::*;

    /// The prompt ids against the model's own tokenizer (`tools/indic_mio/tok_golden.py`). Set `OJAS_MIO_DIR` and
    /// `OJAS_MIO_TOK_GOLDEN`; otherwise the test returns.
    #[test]
    fn prompts_tokenise_like_the_reference() {
        let (Ok(dir), Ok(gold)) = (std::env::var("OJAS_MIO_DIR"), std::env::var("OJAS_MIO_TOK_GOLDEN")) else { return };
        let pr = Prompter::load(Path::new(&dir)).unwrap();
        let cases: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(gold).unwrap()).unwrap();
        for c in &cases {
            let want: Vec<usize> = c["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
            assert_eq!(pr.prompt(c["text"].as_str().unwrap()).unwrap(), want, "{}", c["text"]);
        }
    }
}
