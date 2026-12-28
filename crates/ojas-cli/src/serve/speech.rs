//! Text to speech over HTTP: `ojas serve <model dir>` for a Kokoro, Veena, Svara-TTS, Rumik or Indic-Mio directory.
//!
//! `POST /v1/audio/speech` takes `{"input": text, "voice": name, "language": "Hindi",
//! "response_format": "wav" | "pcm", "stream": true | false, "speed": 1.0, "seed": 1}`.
//! A streamed answer is chunked and begins as soon as the first piece of speech is decoded;
//! the sound is 24 kHz, 16-bit, mono (`wav` carries an open-ended header, `pcm` has none).
//! A client that closes the connection stops the generation within one token step.
//! `GET /v1/audio/voices` lists the voices.

use super::{health, ready, send, send_err, send_json, serve_http_batches, Conn, Front, Loading};
use crate::flags::RunOpts;
use crate::speech_dev::Dev;
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::io::Write;
use std::path::Path;

pub const SAMPLE_RATE: u32 = 24_000;

/// Whether `path` is a directory holding one of the text-to-speech models served here.
pub(crate) fn is_speech_synth_dir(path: &str) -> bool {
    let d = Path::new(path);
    if !d.is_dir() {
        return false;
    }
    let kokoro = d.join("kokoro-v1_0.pth").exists() && d.join("config.json").exists();
    let audio_tokens = d.join("tokenizer.json").exists() && d.join("config.json").exists() && d.join("model.safetensors.index.json").exists() && {
        let t = std::fs::read_to_string(d.join("tokenizer.json")).unwrap_or_default();
        t.contains("<spk_") || t.contains("<|audio|>") || (t.contains("<text>") && t.contains("</audio>") && d.join("codec").join("model.safetensors").exists())
    };
    kokoro || audio_tokens || crate::tts_mio::is_mio(d)
}

pub(crate) struct Wanted {
    text: String,
    voice: Option<String>,
    language: Option<String>,
    wav: bool,
    stream: bool,
    speed: f32,
    seed: u32,
}

impl Wanted {
    /// A request for `text` spoken as a whole, in 24 kHz float samples.
    pub(crate) fn plain(text: &str, voice: Option<String>, language: Option<String>, speed: f32, seed: u32) -> Wanted {
        Wanted { text: text.to_string(), voice, language, wav: false, stream: true, speed: speed.clamp(0.5, 2.0), seed }
    }
}

fn parse(body: &[u8]) -> Result<Wanted, (&'static str, String)> {
    let v: Value = serde_json::from_slice(body).map_err(|e| ("400 Bad Request", format!("the body is not JSON: {e}")))?;
    let text = v["input"].as_str().or_else(|| v["text"].as_str()).filter(|t| !t.trim().is_empty()).ok_or(("400 Bad Request", "input: the text to speak is missing".to_string()))?;
    let format = v["response_format"].as_str().unwrap_or("wav");
    if !matches!(format, "wav" | "pcm") {
        return Err(("400 Bad Request", format!("response_format {format}: wav or pcm")));
    }
    Ok(Wanted {
        text: text.to_string(),
        voice: v["voice"].as_str().map(String::from),
        language: v["language"].as_str().map(String::from),
        wav: format == "wav",
        stream: v["stream"].as_bool().unwrap_or(false),
        speed: v["speed"].as_f64().map_or(1.0, |s| s as f32).clamp(0.5, 2.0),
        seed: v["seed"].as_u64().map_or(1, |s| s as u32),
    })
}

/// An open-ended WAV header: a player reads until the connection ends.
fn open_wav_header() -> Vec<u8> {
    let mut w = Vec::with_capacity(44);
    w.extend_from_slice(b"RIFF");
    w.extend_from_slice(&u32::MAX.to_le_bytes());
    w.extend_from_slice(b"WAVEfmt ");
    w.extend_from_slice(&16u32.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes());
    w.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    w.extend_from_slice(&(SAMPLE_RATE * 2).to_le_bytes());
    w.extend_from_slice(&2u16.to_le_bytes());
    w.extend_from_slice(&16u16.to_le_bytes());
    w.extend_from_slice(b"data");
    w.extend_from_slice(&u32::MAX.to_le_bytes());
    w
}

fn pcm16(samples: &[f32]) -> Vec<u8> {
    samples.iter().flat_map(|&s| ((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes()).collect()
}

/// One piece of a chunked body.
fn write_chunk(stream: &mut Conn, data: &[u8]) -> std::io::Result<()> {
    if data.is_empty() {
        return Ok(());
    }
    stream.write_all(format!("{:x}\r\n", data.len()).as_bytes())?;
    stream.write_all(data)?;
    stream.write_all(b"\r\n")?;
    stream.flush()
}

fn stream_head(wav: bool) -> Vec<u8> {
    let ct = if wav { "audio/wav" } else { "audio/pcm" };
    format!(
        "HTTP/1.1 200 OK\r\nContent-Type: {ct}\r\nTransfer-Encoding: chunked\r\nCache-Control: no-cache\r\nX-Sample-Rate: {SAMPLE_RATE}\r\n{}Connection: close\r\n\r\n",
        super::shared_headers()
    )
    .into_bytes()
}

/// What a loaded model can do for one request: speak the text into `sink`, which returns false
/// to stop, and also stops when `cancel` is raised.
pub(crate) trait Speaker {
    fn name(&self) -> &str;
    /// Where the matrices run: `cpu` or `cuda`.
    fn backend(&self) -> &'static str;
    fn voices(&self) -> Vec<String>;
    /// Why a request cannot be served, before anything is sent (a voice this model does not have).
    fn check(&self, _w: &Wanted) -> Result<(), String> {
        Ok(())
    }
    fn speak(&mut self, w: &Wanted, cancel: &std::sync::atomic::AtomicBool, sink: &mut dyn FnMut(&[f32]) -> bool) -> Result<()>;
    /// Run a short request so the first real one finds its graphs recorded and kernels built.
    fn warm_up(&mut self) -> Result<()> {
        Ok(())
    }
}

struct Kokoro {
    name: String,
    dir: std::path::PathBuf,
    host: ojas_cpu::cpu_tts::Kokoro,
    #[cfg(feature = "cuda")]
    card: Option<ojas_cuda::tts::CudaKokoro>,
    g2p: ojas_cpu::tts_g2p::G2p,
    voices: std::collections::HashMap<String, ojas_cpu::cpu_tts::Voice>,
    dev: Dev,
}

impl Speaker for Kokoro {
    fn name(&self) -> &str {
        &self.name
    }
    fn backend(&self) -> &'static str {
        self.dev.name()
    }
    fn voices(&self) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(self.dir.join("voices"))
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok()?.path().file_stem()?.to_str().map(String::from))
            .collect();
        v.sort();
        v
    }
    fn speak(&mut self, w: &Wanted, cancel: &std::sync::atomic::AtomicBool, sink: &mut dyn FnMut(&[f32]) -> bool) -> Result<()> {
        use ojas_cpu::cpu_tts::{Noise, Voice};
        use ojas_cpu::tts_g2p::{chunks, MAX_PHONEMES};
        let voice_name = w.voice.clone().unwrap_or_else(|| "af_heart".into());
        if !self.voices.contains_key(&voice_name) {
            let p = self.dir.join("voices").join(format!("{voice_name}.pt"));
            if !p.exists() || voice_name.contains(['/', '\\']) {
                bail!("voice {voice_name}: not one of this model's voices");
            }
            self.voices.insert(voice_name.clone(), Voice::load(&p)?);
        }
        let voice = &self.voices[&voice_name];
        for piece in chunks(&self.g2p.phonemes(&w.text), MAX_PHONEMES) {
            if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                break;
            }
            let ids = self.host.cfg.ids(&piece);
            let style = voice.style(ids.len() - 2);
            #[cfg(feature = "cuda")]
            let a = match &self.card {
                Some(card) => card.forward(&ids, style, w.speed, &Noise::Seed(u64::from(w.seed)), None)?,
                None => self.host.forward(&ids, style, w.speed, Noise::Seed(u64::from(w.seed)), None)?,
            };
            #[cfg(not(feature = "cuda"))]
            let a = self.host.forward(&ids, style, w.speed, Noise::Seed(u64::from(w.seed)), None)?;
            if !sink(&a) {
                break;
            }
        }
        Ok(())
    }
}

/// Indic-Mio: the language model and the MioCodec decoder (`crate::tts_mio`).
struct MioSpeaker {
    name: String,
    mio: crate::tts_mio::Mio,
}

impl Speaker for MioSpeaker {
    fn name(&self) -> &str {
        &self.name
    }
    fn backend(&self) -> &'static str {
        self.mio.dev.name()
    }
    fn voices(&self) -> Vec<String> {
        ojas_cpu::miocodec::builtin_voice_names()
    }
    fn check(&self, w: &Wanted) -> Result<(), String> {
        // a request names one of the built-in voices; reading a voice from a file is for the command line
        match w.voice.as_deref() {
            Some(v) if ojas_cpu::miocodec::builtin_voice(v).is_none() => Err(format!("voice {v:?}: one of {}", self.voices().join(", "))),
            _ => Ok(()),
        }
    }
    fn warm_up(&mut self) -> Result<()> {
        let never = std::sync::atomic::AtomicBool::new(false);
        let (keep, max) = (self.mio.max_new, self.mio.max_new);
        self.mio.max_new = 56.min(max);
        let r = self.mio.speak("namaste", None, 1, &never, &mut |_| true);
        self.mio.max_new = keep;
        r.map(|_| ())
    }
    fn speak(&mut self, w: &Wanted, cancel: &std::sync::atomic::AtomicBool, sink: &mut dyn FnMut(&[f32]) -> bool) -> Result<()> {
        // a streamed reply starts early and uses running statistics; a whole one is decoded with the utterance's own
        self.mio.live = w.stream;
        self.mio.speak(&w.text, w.voice.as_deref(), w.seed, cancel, sink).map(|_| ())
    }
}

struct AudioTokens {
    name: String,
    pr: crate::tts_llm::Prompter,
    llm: Box<dyn ojas_cpu::tts_lm::AudioLm>,
    codec: crate::tts_llm::Codec,
    dev: Dev,
    /// Frames in the first piece, in later ones, and of context before and after each (Rumik: the first two only).
    frames: (usize, usize, usize, usize),
    top_k: usize,
}

impl AudioTokens {
    fn default_sampling(&self) -> ojas_cpu::tts_lm::Sampling {
        let (temp, top_p, rep) = match self.pr.kind {
            crate::tts_llm::Kind::Veena => (0.4, 0.9, 1.05),
            crate::tts_llm::Kind::Svara => (0.75, 0.9, 1.1),
            crate::tts_llm::Kind::Rumik => (0.8, 1.0, 1.0),
        };
        ojas_cpu::tts_lm::Sampling { temp, top_p, rep, seed: 1 }
    }

    /// Generate and stream `ids` through whichever codec this model has.
    fn stream(&mut self, ids: &[usize], sp: &ojas_cpu::tts_lm::Sampling, max_new: usize, frames: (usize, usize, usize, usize), cancel: &std::sync::atomic::AtomicBool, sink: &mut dyn FnMut(&[f32]) -> bool) -> Result<()> {
        use crate::tts_llm::Codec;
        match &self.codec {
            Codec::Snac(snac) => crate::tts_llm::stream_speech(&mut *self.llm, &**snac, ids, sp, max_new, frames, cancel, sink)?,
            Codec::Mimi(mimi, layout) => crate::tts_rumik::stream_rumik(&mut *self.llm, &**mimi, *layout, ids, sp, max_new, (frames.0, frames.1), cancel, sink)?,
        };
        Ok(())
    }
}

impl Speaker for AudioTokens {
    fn name(&self) -> &str {
        &self.name
    }
    fn backend(&self) -> &'static str {
        self.dev.name()
    }
    fn voices(&self) -> Vec<String> {
        match self.pr.kind {
            crate::tts_llm::Kind::Veena => ["kavya", "agastya", "maitri", "vinaya"].map(String::from).to_vec(),
            crate::tts_llm::Kind::Svara => vec!["Female".into(), "Male".into()],
            crate::tts_llm::Kind::Rumik => ["ira", "aisha", "siya", "zoya"].map(String::from).to_vec(),
        }
    }
    fn warm_up(&mut self) -> Result<()> {
        use crate::tts_llm::Kind;
        let speaker = match self.pr.kind {
            Kind::Veena => "kavya",
            Kind::Rumik => "Ira",
            Kind::Svara => "Hindi (Female)",
        };
        let ids = self.pr.prompt("namaste", speaker).map_err(|e| anyhow::anyhow!("{e}"))?;
        let sp = self.default_sampling();
        let never = std::sync::atomic::AtomicBool::new(false);
        self.llm.set_top_k(self.top_k);
        let frames = if self.pr.kind == Kind::Rumik { (1, 2, 0, 0) } else { (1, 2, 8, 2) };
        self.stream(&ids, &sp, if self.pr.kind == Kind::Rumik { 64 } else { 56 }, frames, &never, &mut |_| true)?;
        Ok(())
    }
    fn speak(&mut self, w: &Wanted, cancel: &std::sync::atomic::AtomicBool, sink: &mut dyn FnMut(&[f32]) -> bool) -> Result<()> {
        use crate::tts_llm::Kind;
        use ojas_cpu::tts_lm::Sampling;
        let speaker = match (self.pr.kind, &w.language, &w.voice) {
            (Kind::Veena, _, v) => v.clone().unwrap_or_else(|| "kavya".into()),
            (Kind::Svara, Some(l), Some(v)) => format!("{l} ({v})"),
            (Kind::Svara, None, Some(v)) => v.clone(),
            (Kind::Svara, Some(l), None) => format!("{l} (Female)"),
            (Kind::Svara, None, None) => "Hindi (Female)".into(),
            (Kind::Rumik, _, v) => crate::tts_rumik::speaker_name(v.as_deref()),
        };
        let ids = self.pr.prompt(&w.text, &speaker).map_err(|e| anyhow::anyhow!("{e}"))?;
        let (t, p, r) = match self.pr.kind {
            Kind::Veena => (0.4, 0.9, 1.05),
            Kind::Svara => (0.75, 0.9, 1.1),
            Kind::Rumik => (0.8, 1.0, 1.0),
        };
        let sp = Sampling { temp: t, top_p: p, rep: r, seed: w.seed };
        let max_new = match self.pr.kind {
            Kind::Veena => crate::tts_llm::veena_max_tokens(w.text.chars().count()),
            Kind::Svara => 2048,
            // the cache holds a 4096-token window
            Kind::Rumik => 2048.min(4096usize.saturating_sub(ids.len() + 8)),
        };
        self.llm.set_top_k(self.top_k);
        self.stream(&ids, &sp, max_new, self.frames, cancel, sink)
    }
}

pub(crate) fn load(path: &str, opts: &RunOpts) -> Result<Box<dyn Speaker>> {
    use crate::speech_dev::{load_lm, quant_named, Dev};
    use crate::tts_llm::{load_mimi, load_snac, AUDIO_BASE, BOOK, SOS};
    use ojas_cpu::tts_lm::Quant;
    let dir = Path::new(path);
    let name = dir.file_name().and_then(|n| n.to_str()).unwrap_or("tts").to_string();
    let dev = Dev::of(opts)?;
    if dir.join("kokoro-v1_0.pth").exists() {
        let host = ojas_cpu::cpu_tts::Kokoro::load(dir)?;
        #[cfg(feature = "cuda")]
        let card = if dev == Dev::Cuda { Some(ojas_cuda::tts::CudaKokoro::new(dir)?) } else { None };
        let g2p = ojas_cpu::tts_g2p::G2p::load(&dir.join("lexicon.tsv"))?;
        return Ok(Box::new(Kokoro { name, dir: dir.to_path_buf(), host, #[cfg(feature = "cuda")] card, g2p, voices: Default::default(), dev }));
    }
    if crate::tts_mio::is_mio(dir) {
        let mio = crate::tts_mio::Mio::load(dir, opts, 2048 + 256)?;
        return Ok(Box::new(MioSpeaker { name, mio }));
    }
    let pr = crate::tts_llm::Prompter::load(dir)?;
    // the card serves 8-bit weights unless asked otherwise; the host 4-bit ones
    let quant = quant_named(opts, if dev == Dev::Cpu { Quant::Int4 } else { Quant::Int8 })?;
    if pr.kind == crate::tts_llm::Kind::Rumik {
        // CC BY-NC 4.0 weights: for evaluation; the codec folder is the one bundled with the checkpoint unless `--snac` names another
        let layout = crate::tts_rumik::Layout::load(dir)?;
        let (lo, rows) = layout.head();
        let llm = load_lm(dev, dir, quant, lo, rows, 4096, None)?;
        let codec_dir = opts.snac.clone().map(std::path::PathBuf::from).unwrap_or_else(|| dir.join("codec"));
        let mimi = load_mimi(dev, &codec_dir, layout.quantizers)?;
        let v: Vec<usize> = opts.tts_frames.as_deref().unwrap_or("2,6").split(',').filter_map(|x| x.trim().parse().ok()).collect();
        let frames = (v.first().copied().unwrap_or(2).max(1), v.get(1).copied().unwrap_or(6).max(1), 0, 0);
        return Ok(Box::new(AudioTokens { name, pr, llm, codec: crate::tts_llm::Codec::Mimi(mimi, layout), frames, top_k: opts.tts_top_k.unwrap_or(30), dev }));
    }
    let snac_dir = opts.snac.clone().map(std::path::PathBuf::from).unwrap_or_else(|| dir.parent().unwrap_or(dir).join("snac_24khz"));
    let llm = load_lm(dev, dir, quant, SOS, AUDIO_BASE + 7 * BOOK - SOS, 4096, None)?;
    let snac = load_snac(dev, &snac_dir)?;
    let frames = {
        let v: Vec<usize> = opts.tts_frames.as_deref().unwrap_or("2,4,8,4").split(',').filter_map(|x| x.trim().parse().ok()).collect();
        anyhow::ensure!(v.len() == 4, "--tts-frames first,chunk,left,right (frames)");
        (v[0].max(1), v[1].max(1), v[2], v[3])
    };
    Ok(Box::new(AudioTokens { name, pr, llm, codec: crate::tts_llm::Codec::Snac(snac), frames, top_k: 0, dev }))
}

pub(crate) fn serve(path: &str, opts: &RunOpts, front: Front, loading: Loading) -> Result<()> {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    let t = std::time::Instant::now();
    let mut model = load(path, opts)?;
    model.warm_up()?;
    let load_s = t.elapsed().as_secs_f64();
    eprintln!("  {} | text to speech | on {} | loaded in {load_s:.1}s", model.name(), model.backend());
    eprintln!("  listening on {}  ({})", front.url(), front.auth.describe());
    eprintln!("  POST /v1/audio/speech  GET /v1/audio/voices  GET /health  GET /ready  GET /v1/models  GET /props");
    let props = json!({"model": model.name(), "kind": "text-to-speech", "backend": model.backend(), "sample_rate": SAMPLE_RATE,
        "audio": ["wav", "pcm"], "streaming": true, "voices": model.voices(), "load_seconds": load_s});
    loading.finish();
    super::drain_on_sigterm(std::time::Duration::from_secs_f64(opts.drain_secs.max(0.0)));
    serve_http_batches(&front, 1, |batch| {
        for (mut stream, req, route) in batch {
            match (req.method.as_str(), route.as_str()) {
                ("POST", "/v1/audio/speech" | "/audio/speech") => {
                    let w = match parse(&req.body) {
                        Ok(w) => w,
                        Err((status, msg)) => {
                            send_err(&mut stream, status, &msg);
                            continue;
                        }
                    };
                    if let Err(msg) = model.check(&w) {
                        send_err(&mut stream, "400 Bad Request", &msg);
                        continue;
                    }
                    let t0 = std::time::Instant::now();
                    // A watcher raises the flag the moment the client goes away.
                    let cancel = Arc::new(AtomicBool::new(false));
                    let done = Arc::new(AtomicBool::new(false));
                    let watcher = stream.try_clone().ok().map(|probe| {
                        let (c, d) = (cancel.clone(), done.clone());
                        std::thread::spawn(move || {
                            while !d.load(Ordering::Relaxed) {
                                if probe.closed() {
                                    c.store(true, Ordering::Relaxed);
                                    break;
                                }
                                std::thread::sleep(std::time::Duration::from_millis(4));
                            }
                        })
                    });
                    let mut sent = 0usize;
                    let mut first = None;
                    let result = if w.stream {
                        let mut ok = stream.write_all(&stream_head(w.wav)).is_ok();
                        if ok && w.wav {
                            ok = write_chunk(&mut stream, &open_wav_header()).is_ok();
                        }
                        if !ok {
                            cancel.store(true, Ordering::Relaxed);
                        }
                        let r = model.speak(&w, &cancel, &mut |pcm| {
                            first.get_or_insert(t0.elapsed().as_secs_f64());
                            sent += pcm.len();
                            let ok = write_chunk(&mut stream, &pcm16(pcm)).is_ok();
                            if !ok {
                                cancel.store(true, Ordering::Relaxed);
                            }
                            ok
                        });
                        let _ = stream.write_all(b"0\r\n\r\n").and_then(|_| stream.flush());
                        r
                    } else {
                        let mut audio: Vec<f32> = vec![];
                        let r = model.speak(&w, &cancel, &mut |pcm| {
                            first.get_or_insert(t0.elapsed().as_secs_f64());
                            audio.extend_from_slice(pcm);
                            true
                        });
                        sent = audio.len();
                        match &r {
                            Ok(()) if !cancel.load(Ordering::Relaxed) => {
                                let body = if w.wav { crate::tts::wav_bytes(&audio) } else { pcm16(&audio) };
                                send(&mut stream, "200 OK", if w.wav { "audio/wav" } else { "audio/pcm" }, &body);
                            }
                            Ok(()) => {}
                            Err(e) => send_err(&mut stream, "500 Internal Server Error", &format!("{e:#}")),
                        }
                        r
                    };
                    done.store(true, Ordering::Relaxed);
                    if let Some(h) = watcher {
                        let _ = h.join();
                    }
                    let secs = sent as f64 / f64::from(SAMPLE_RATE);
                    match result {
                        Ok(()) => eprintln!(
                            "  spoke {secs:.2}s of audio in {:.2}s (first sound {:.0} ms){}",
                            t0.elapsed().as_secs_f64(),
                            first.unwrap_or(0.0) * 1e3,
                            if cancel.load(Ordering::Relaxed) { ", stopped by the client" } else { "" }
                        ),
                        Err(e) => eprintln!("  speech failed: {e:#}"),
                    }
                }
                ("GET", "/v1/audio/voices") => send_json(&mut stream, "200 OK", &json!({"voices": model.voices()})),
                ("GET", "/props") => send_json(&mut stream, "200 OK", &props),
                ("GET", "/health") => health(&mut stream),
                ("GET", "/ready") => ready(&mut stream),
                ("GET", "/v1/models") => send_json(&mut stream, "200 OK", &json!({"object": "list", "data": [{"id": model.name(), "object": "model", "owned_by": "ojas"}]})),
                _ => send_err(&mut stream, "404 Not Found", &format!("no route for {} {}", req.method, route)),
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_request_is_read() {
        let w = parse(br#"{"input":"hello","voice":"kavya","stream":true,"response_format":"pcm","speed":9}"#).unwrap();
        assert!(w.stream && !w.wav && w.speed == 2.0 && w.voice.as_deref() == Some("kavya"));
        assert!(parse(br#"{"input":"  "}"#).is_err());
        assert!(parse(br#"{"input":"x","response_format":"mp3"}"#).is_err());
        assert!(parse(b"nope").is_err());
    }

    #[test]
    fn the_open_wav_header_is_forty_four_bytes() {
        let h = open_wav_header();
        assert_eq!(h.len(), 44);
        assert_eq!(&h[..4], b"RIFF");
        assert_eq!(&h[36..40], b"data");
    }

    #[test]
    fn samples_are_clipped_to_sixteen_bits() {
        assert_eq!(pcm16(&[0.0, 2.0, -2.0]), vec![0, 0, 0xff, 0x7f, 0x01, 0x80]);
    }
}
