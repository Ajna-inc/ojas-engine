//! `ojas serve <chat model> --voice-stt <speech model> --voice-tts <speech synthesis dir>`:
//! one WebSocket, `GET /v1/voice`, that listens, thinks and answers aloud.
//!
//! The caller sends 16-bit mono PCM in binary frames; the server finds where each utterance
//! ends, transcribes it, has the chat model write the reply, and sends the spoken reply back
//! as 24 kHz 16-bit mono PCM in binary frames. Text frames both ways are JSON (see
//! docs/VOICE_ROUTE.md). Each stage owns a thread, a card stream and its weights, and all
//! stay loaded: speech to text, the chat model and text to speech run one after another
//! for a turn but overlap across clauses: the first clause of the reply is spoken while the
//! chat model writes the rest. Speech from the caller while a reply is under way stops
//! it at once.

#[cfg(not(feature = "cuda"))]
use super::{Front, Loading};
#[cfg(not(feature = "cuda"))]
use crate::flags::RunOpts;

/// Cuts streamed reply text into pieces to speak: at a comma, a full stop and the like
/// once a few words are in, so speech begins while the rest is still being written.
pub(crate) struct Splitter {
    buf: String,
    first: bool,
}

const STRONG: &[char] = &['.', '!', '?', '\u{0964}', '\u{2026}'];
const WEAK: &[char] = &[',', ';', ':', '\u{060C}', '\u{3001}'];

impl Splitter {
    pub(crate) fn new() -> Splitter {
        Splitter { buf: String::new(), first: true }
    }

    fn take(&mut self, end: usize) -> Option<String> {
        let clause: String = self.buf[..end].to_string();
        self.buf = self.buf[end..].trim_start().to_string();
        self.first = false;
        let clause = speakable(&clause);
        (!clause.is_empty()).then_some(clause)
    }

    /// Add reply text; the pieces now ready to speak.
    pub(crate) fn push(&mut self, piece: &str) -> Vec<String> {
        self.buf.push_str(piece);
        let mut out = Vec::new();
        'again: loop {
            let chars: Vec<(usize, char)> = self.buf.char_indices().collect();
            for (k, &(i, c)) in chars.iter().enumerate() {
                let strong = STRONG.contains(&c) || c == '\n';
                if !strong && !WEAK.contains(&c) {
                    continue;
                }
                // The next character must be here and a space: "3.5" and "a,b" stay whole.
                let Some(&(_, next)) = chars.get(k + 1) else { break };
                if c != '\n' && !next.is_whitespace() {
                    continue;
                }
                let end = i + c.len_utf8();
                let words = self.buf[..end].split_whitespace().count();
                let need = match (self.first, strong) {
                    (true, true) => 2,
                    (true, false) => 3,
                    (false, true) => 4,
                    (false, false) => 7,
                };
                if words >= need {
                    if let Some(clause) = self.take(end) {
                        out.push(clause);
                    }
                    continue 'again;
                }
            }
            // No stop in a long run: cut at the last space.
            if self.buf.split_whitespace().count() > 28 {
                // after the 24th word
                let mut words = 0;
                let mut at = None;
                let mut in_word = false;
                for (i, c) in self.buf.char_indices() {
                    if c.is_whitespace() {
                        if in_word {
                            words += 1;
                            if words == 24 {
                                at = Some(i);
                                break;
                            }
                        }
                        in_word = false;
                    } else {
                        in_word = true;
                    }
                }
                if let Some(at) = at {
                    if let Some(clause) = self.take(at) {
                        out.push(clause);
                    }
                    continue 'again;
                }
            }
            return out;
        }
    }

    /// The reply is over: whatever is left.
    pub(crate) fn finish(&mut self) -> Option<String> {
        let end = self.buf.len();
        self.take(end)
    }
}

/// Text as it should be spoken: no markup, no pictographs, one space between words.
pub(crate) fn speakable(s: &str) -> String {
    let mut t = s.to_string();
    while let Some(a) = t.find("<think>") {
        match t[a..].find("</think>") {
            Some(b) => t.replace_range(a..a + b + "</think>".len(), ""),
            None => t.truncate(a),
        }
    }
    let clean: String = t
        .chars()
        .filter(|&c| !matches!(c, '*' | '_' | '#' | '`' | '~' | '|' | '<' | '>' | '[' | ']' | '{' | '}')
            && !(c as u32 >= 0x1F000 || (0x2600..0x27C0).contains(&(c as u32)) || c == '\u{FE0F}' || c == '\u{200D}'))
        .collect();
    let joined = clean.split_whitespace().collect::<Vec<_>>().join(" ");
    if joined.chars().any(char::is_alphanumeric) { joined } else { String::new() }
}

/// Signed 16-bit little-endian bytes of float samples.
pub(crate) fn pcm16_le(samples: &[f32]) -> Vec<u8> {
    samples.iter().flat_map(|&s| ((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes()).collect()
}

/// Samples from the little-endian bytes of a binary frame (an odd last byte is dropped).
pub(crate) fn samples_of(bytes: &[u8]) -> Vec<i16> {
    bytes.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect()
}

#[cfg(not(feature = "cuda"))]
pub(crate) fn serve(_model: &str, _opts: &RunOpts, _context: usize, _front: Front, _loading: Loading) -> anyhow::Result<()> {
    anyhow::bail!("the voice route needs the cuda feature")
}

#[cfg(feature = "cuda")]
pub(crate) use run::serve;

#[cfg(feature = "cuda")]
mod run {
    use super::super::{endpoint, ws, Conn, Front, Loading, Request};
    use super::{pcm16_le, samples_of, Splitter};
    use crate::flags::RunOpts;
    use anyhow::{Context, Result};
    use serde_json::{json, Value};
    use std::io::{BufReader, Write};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::mpsc::{channel, Receiver, Sender};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    const OUT_RATE: u32 = 24_000;
    const STT_RATE: u32 = 16_000;
    const DEFAULT_SYSTEM: &str = "You are a friendly voice assistant on a phone call. Answer in one to three short \
        spoken sentences. Use plain words only: no lists, no markdown, no emoji, no symbols.";

    fn ms(d: Duration) -> f64 {
        (d.as_secs_f64() * 1e4).round() / 10.0
    }

    // ---- what the stages send the session -------------------------------------------------

    enum Client {
        /// The `start` message.
        Start(Value),
        /// Speech began (the caller is talking).
        Speech,
        /// Silence reached the early mark: audio so far, 16 kHz.
        Early(Vec<f32>, Instant),
        /// Speech came back after the early mark.
        Resumed,
        /// The utterance ended; `epoch` is the interrupt count when it did.
        End { pcm: Option<Vec<f32>>, epoch: u64, at: Instant, forced: bool },
        /// Text typed in place of speech.
        Say(String, u64),
        /// Forget the conversation so far.
        Reset,
        Close,
    }

    enum Ev {
        Client(Client),
        Stt { turn: u64, text: String },
        LlmText { turn: u64, piece: String },
        LlmDone { turn: u64, tokens: usize, trimmed: usize, error: Option<String> },
        Audio { turn: u64, idx: usize, pcm: Vec<u8> },
        TtsDone { turn: u64, idx: usize, error: Option<String> },
        Fail { turn: u64, msg: String },
    }

    struct SttJob {
        turn: u64,
        pcm: Vec<f32>,
        language: Option<String>,
        cancel: Arc<AtomicBool>,
        tx: Sender<Ev>,
    }

    struct LlmJob {
        turn: u64,
        system: String,
        turns: Vec<(String, String)>,
        reset: bool,
        cancel: Arc<AtomicBool>,
        tx: Sender<Ev>,
    }

    struct TtsJob {
        turn: u64,
        idx: usize,
        text: String,
        voice: Option<String>,
        language: Option<String>,
        speed: f32,
        cancel: Arc<AtomicBool>,
        tx: Sender<Ev>,
    }

    // ---- the connection's writing side ---------------------------------------------------

    /// Everything written to the caller goes through one lock, so a frame is never torn and
    /// an interrupt waits at most for the frame being written.
    struct Out {
        conn: Mutex<Conn>,
        last_audio: Mutex<Option<Instant>>,
    }

    impl Out {
        fn text(&self, v: &Value) -> bool {
            let mut c = self.conn.lock().unwrap_or_else(|e| e.into_inner());
            c.write_all(&ws::frame(ws::TEXT, v.to_string().as_bytes())).and_then(|_| c.flush()).is_ok()
        }

        /// Send audio unless the turn has been cancelled, which is read under the lock so no
        /// audio follows an interrupt.
        fn audio(&self, cancel: &AtomicBool, pcm: &[u8]) -> bool {
            let mut c = self.conn.lock().unwrap_or_else(|e| e.into_inner());
            if cancel.load(Ordering::Acquire) {
                return false;
            }
            let ok = c.write_all(&ws::frame(ws::BINARY, pcm)).and_then(|_| c.flush()).is_ok();
            *self.last_audio.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
            ok
        }

        fn raw(&self, bytes: &[u8]) {
            let mut c = self.conn.lock().unwrap_or_else(|e| e.into_inner());
            let _ = c.write_all(bytes).and_then(|_| c.flush());
        }
    }

    /// What the reading thread and the session both see.
    struct Shared {
        out: Out,
        /// The cancel flag of the turn now running.
        cancel: Mutex<Arc<AtomicBool>>,
        /// A reply is being made or spoken: speech now interrupts it.
        active: AtomicBool,
        /// Interrupts so far; an utterance that ended before the latest one is stale.
        epoch: AtomicU64,
        /// Reply audio made but not yet sent, ms.
        queued_ms: AtomicU64,
    }

    impl Shared {
        /// Stop the reply: no more audio from this instant, and every stage told.
        fn interrupt(&self, frame_at: Instant, detect_ms: u32) {
            let mut c = self.out.conn.lock().unwrap_or_else(|e| e.into_inner());
            self.cancel.lock().unwrap_or_else(|e| e.into_inner()).store(true, Ordering::Release);
            self.active.store(false, Ordering::Release);
            self.epoch.fetch_add(1, Ordering::AcqRel);
            let stopped = frame_at.elapsed();
            let last = *self.out.last_audio.lock().unwrap_or_else(|e| e.into_inner());
            let tail = last.map_or(0.0, |l| ms(l.saturating_duration_since(frame_at)));
            let msg = json!({"type": "interrupted", "stop_ms": (stopped.as_secs_f64() * 1e6).round() / 1e3, "last_audio_after_frame_ms": tail, "detect_speech_ms": detect_ms,
                "discarded_audio_ms": self.queued_ms.swap(0, Ordering::AcqRel)});
            let _ = c.write_all(&ws::frame(ws::TEXT, msg.to_string().as_bytes())).and_then(|_| c.flush());
        }
    }

    // ---- the stage threads ------------------------------------------------------------------

    fn own_vram_mb() -> Option<u64> {
        let out = std::process::Command::new("nvidia-smi")
            .args(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]).output().ok()?;
        let me = std::process::id().to_string();
        String::from_utf8_lossy(&out.stdout).lines().find_map(|l| {
            let (pid, mb) = l.split_once(',')?;
            (pid.trim() == me).then(|| mb.trim().parse().ok()).flatten()
        })
    }

    fn rss_mb() -> f64 {
        std::fs::read_to_string("/proc/self/status").ok()
            .and_then(|s| s.lines().find(|l| l.starts_with("VmRSS:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok()))
            .map_or(0.0, |kb| kb / 1024.0)
    }

    /// The speech-to-text stage: the Whisper model on the card, or a `tinyasr` pack on the host.
    enum Listen {
        Card(Card),
        Pack(crate::tinyasr_cmd::Tiny),
    }

    struct Card {
        bpe: ojas_tokenize::Bpe,
        model: ojas_cuda::CudaWhisper,
        langs: Vec<u32>,
        lang_ids: Vec<(String, u32)>,
    }

    fn load_listener(path: &str) -> Result<Listen> {
        use ojas_cpu::whisper_decode::SpeechModel;
        if crate::tinyasr_cmd::is_pack(path) {
            let mut tiny = crate::tinyasr_cmd::Tiny::load(path, crate::backend::Device::Auto)?;
            // the voice route end-points the speech itself: one pass per utterance
            tiny.set_direct(std::env::var("OJAS_TINYASR_DIRECT").map_or(true, |v| v != "0"));
            return Ok(Listen::Pack(tiny));
        }
        let mut g = ojas_formats::gguf::Gguf::open(path).with_context(|| format!("opening {path}"))?;
        let bpe = ojas_tokenize::Bpe::from_gguf(&g);
        let model = ojas_cuda::CudaWhisper::load(0, &mut g).with_context(|| format!("loading {path} as a speech model on the card"))?;
        model.set_context_step(2);
        let mt = model.meta();
        let langs: Vec<u32> = (mt.sot + 1..mt.transcribe).collect();
        let lang_ids = langs.iter().filter_map(|&id| {
            let name = bpe.decode(id as usize);
            name.strip_prefix("<|")?.strip_suffix("|>").map(|c| (c.to_string(), id))
        }).collect();
        Ok(Listen::Card(Card { bpe, model, langs, lang_ids }))
    }

    impl Listen {
        fn hear(&self, pcm: &[f32], language: Option<&str>) -> Result<String> {
            match self {
                Listen::Card(c) => c.hear(pcm, language),
                Listen::Pack(t) => {
                    // A pack with several languages hears its first when the session names none.
                    let language = language.or_else(|| t.langs.first().map(String::as_str));
                    let deadline = Some(Instant::now() + Duration::from_millis(2500) + Duration::from_secs_f32(pcm.len() as f32 / STT_RATE as f32 * 0.5));
                    match t.run(pcm, language, deadline) {
                        Ok((_, sentences)) => Ok(sentences.into_iter().map(|(_, _, text)| text).collect::<Vec<_>>().join(" ").trim().to_string()),
                        Err(crate::tinyasr_cmd::Stop::OutOfTime) => Ok(String::new()),
                        Err(crate::tinyasr_cmd::Stop::Language(m)) => anyhow::bail!("{m}"),
                    }
                }
            }
        }
    }

    impl Card {
        fn hear(&self, pcm: &[f32], language: Option<&str>) -> Result<String> {
            use ojas_cpu::whisper_decode::{transcribe_on, DecodeOpts, SpeechModel};
            let mt = self.model.meta();
            let language = language.and_then(|l| self.lang_ids.iter().find(|(c, _)| c == l).map(|(_, id)| *id));
            let languages: &[u32] = if language.is_none() && !self.langs.is_empty() { &self.langs } else { &[] };
            let o = DecodeOpts { language, languages, mixed: None, prompt: &[], sot_prev: None, no_speech: None, timestamps: false,
                temperature: 0.0,
                deadline: Some(Instant::now() + Duration::from_millis(2500) + Duration::from_secs_f32(pcm.len() as f32 / STT_RATE as f32 * 0.5)) };
            // A decode that is looping on noise runs out of time and counts as no speech.
            let Some(t) = transcribe_on(&self.model, pcm, &o)? else { return Ok(String::new()) };
            let bytes: Vec<u8> = t.segments.iter().flat_map(|s| s.tokens.iter().filter(|&&t| t < mt.eot))
                .flat_map(|&t| self.bpe.decode_bytes(t as usize)).collect();
            Ok(String::from_utf8_lossy(&bytes).trim().to_string())
        }
    }

    fn listener_thread(path: String, default_language: Option<String>, ready: Sender<Result<f64>>, jobs: Receiver<SttJob>) {
        let t = Instant::now();
        let l = match load_listener(&path) {
            Ok(l) => l,
            Err(e) => return drop(ready.send(Err(e))),
        };
        // Two passes: the first records the decoder's graph.
        let tone: Vec<f32> = (0..STT_RATE as usize * 3 / 2).map(|i| (i as f32 * 0.05).sin() * 0.2).collect();
        for _ in 0..2 {
            let _ = l.hear(&tone, Some("en"));
        }
        let _ = ready.send(Ok(t.elapsed().as_secs_f64()));
        for job in jobs {
            if job.cancel.load(Ordering::Acquire) {
                continue;
            }
            let language = job.language.as_deref().or(default_language.as_deref()).filter(|l| *l != "auto");
            match l.hear(&job.pcm, language) {
                Ok(text) => drop(job.tx.send(Ev::Stt { turn: job.turn, text })),
                Err(e) => drop(job.tx.send(Ev::Fail { turn: job.turn, msg: format!("speech to text: {e:#}") })),
            }
        }
    }

    fn speaker_thread(path: String, opts: RunOpts, ready: Sender<Result<f64>>, jobs: Receiver<TtsJob>) {
        let t = Instant::now();
        let mut model = match super::super::speech::load(&path, &opts) {
            Ok(m) => m,
            Err(e) => return drop(ready.send(Err(e))),
        };
        let never = AtomicBool::new(false);
        for _ in 0..2 {
            let w = super::super::speech::Wanted::plain("Hello, how can I help you today?", None, None, 1.0, 1);
            let _ = model.speak(&w, &never, &mut |_| true);
        }
        let _ = ready.send(Ok(t.elapsed().as_secs_f64()));
        for job in jobs {
            if job.cancel.load(Ordering::Acquire) {
                let _ = job.tx.send(Ev::TtsDone { turn: job.turn, idx: job.idx, error: None });
                continue;
            }
            let w = super::super::speech::Wanted::plain(&job.text, job.voice.clone(), job.language.clone(), job.speed, 1);
            let r = model.speak(&w, &job.cancel, &mut |pcm| {
                let ok = job.tx.send(Ev::Audio { turn: job.turn, idx: job.idx, pcm: pcm16_le(pcm) }).is_ok();
                ok && !job.cancel.load(Ordering::Acquire)
            });
            let error = r.err().map(|e| format!("text to speech: {e:#}"));
            let _ = job.tx.send(Ev::TtsDone { turn: job.turn, idx: job.idx, error });
        }
    }

    // ---- a turn ----------------------------------------------------------------------------

    enum Held {
        Text(Value),
        Audio(Vec<u8>),
    }

    struct Turn {
        id: u64,
        cancel: Arc<AtomicBool>,
        confirmed: bool,
        held: Vec<Held>,
        t_start: Instant,
        t_confirm: Option<Instant>,
        user: String,
        heard: bool,
        splitter: Splitter,
        clauses: Vec<String>,
        tts_done: usize,
        llm_done: bool,
        reply: String,
        audio_idx: Option<usize>,
        t_llm: Option<Instant>,
        first_clause_ms: Option<f64>,
        t_tts: Option<Instant>,
        tts_first_ms: Option<f64>,
        first_byte_ms: Option<f64>,
        first_audio_ms: Option<f64>,
        stt_ms: Option<f64>,
        tokens: usize,
        audio_bytes: usize,
    }

    #[derive(Clone)]
    struct Settings {
        system: String,
        voice: Option<String>,
        language: Option<String>,
        stt_language: Option<String>,
        speed: f32,
    }

    struct Session<'a> {
        shared: Arc<Shared>,
        stt: &'a Sender<SttJob>,
        llm: &'a Sender<LlmJob>,
        tts: &'a Sender<TtsJob>,
        tx: Sender<Ev>,
        set: Settings,
        history: Vec<(String, String)>,
        turn: Option<Turn>,
        next_turn: u64,
        reset_llm: bool,
        served: u64,
        /// Reply audio waiting to be sent at the pace of playback.
        queue: std::collections::VecDeque<Vec<u8>>,
        queued: usize,
        clock: Option<Instant>,
        sent_bytes: usize,
        lead_ms: u32,
    }

    impl Session<'_> {
        fn send(&mut self, v: Value) {
            match &mut self.turn {
                Some(t) if !t.confirmed => t.held.push(Held::Text(v)),
                _ => drop(self.shared.out.text(&v)),
            }
        }

        fn begin(&mut self, pcm: Option<Vec<f32>>, said: Option<String>, confirmed: bool, at: Instant) {
            self.next_turn += 1;
            let cancel = Arc::new(AtomicBool::new(false));
            *self.shared.cancel.lock().unwrap_or_else(|e| e.into_inner()) = cancel.clone();
            let id = self.next_turn;
            self.turn = Some(Turn {
                id, cancel: cancel.clone(), confirmed, held: Vec::new(), t_start: Instant::now(), t_confirm: confirmed.then_some(at),
                user: String::new(), heard: false, splitter: Splitter::new(), clauses: Vec::new(), tts_done: 0, llm_done: false,
                reply: String::new(), audio_idx: None, t_llm: None, first_clause_ms: None, t_tts: None, tts_first_ms: None,
                first_byte_ms: None, first_audio_ms: None, stt_ms: None, tokens: 0, audio_bytes: 0,
            });
            if confirmed {
                self.shared.active.store(true, Ordering::Release);
            }
            match (pcm, said) {
                (Some(pcm), _) => {
                    let _ = self.stt.send(SttJob { turn: id, pcm, language: self.set.stt_language.clone(), cancel, tx: self.tx.clone() });
                }
                (None, Some(text)) => {
                    let _ = self.tx.send(Ev::Stt { turn: id, text });
                }
                (None, None) => {}
            }
        }

        /// The utterance behind an early start is final: what was held goes out.
        fn confirm(&mut self, at: Instant) {
            let Some(t) = self.turn.as_mut() else { return };
            if t.confirmed {
                return;
            }
            t.confirmed = true;
            t.t_confirm = Some(at);
            self.shared.active.store(true, Ordering::Release);
            let held = std::mem::take(&mut t.held);
            for h in held {
                match h {
                    Held::Text(v) => drop(self.shared.out.text(&v)),
                    Held::Audio(a) => self.enqueue(a),
                }
            }
            self.pump();
        }

        fn enqueue(&mut self, a: Vec<u8>) {
            self.queued += a.len();
            self.queue.push_back(a);
            self.shared.queued_ms.store((self.queued / 48) as u64, Ordering::Release);
        }

        /// Send queued audio while it is less than the lead ahead of playback.
        fn pump(&mut self) {
            const SLICE: usize = 4800;
            let Some(t) = self.turn.as_ref() else { return };
            if !t.confirmed {
                return;
            }
            let (cancel, at) = (t.cancel.clone(), t.t_confirm);
            while let Some(front) = self.queue.front_mut() {
                let ahead = match self.clock {
                    Some(c) => (self.sent_bytes as f64 / 48.0) - c.elapsed().as_secs_f64() * 1000.0,
                    None => 0.0,
                };
                if self.lead_ms > 0 && ahead >= f64::from(self.lead_ms) {
                    break;
                }
                let n = if self.lead_ms == 0 { front.len() } else { front.len().min(SLICE) };
                let slice: Vec<u8> = front.drain(..n).collect();
                if front.is_empty() {
                    self.queue.pop_front();
                }
                self.queued -= slice.len();
                if !self.shared.out.audio(&cancel, &slice) {
                    self.queue.clear();
                    self.queued = 0;
                    break;
                }
                if self.clock.is_none() {
                    self.clock = Some(Instant::now());
                    if let (Some(t), Some(at)) = (self.turn.as_mut(), at) {
                        t.first_byte_ms = Some(ms(at.elapsed()));
                    }
                }
                self.sent_bytes += slice.len();
            }
            self.shared.queued_ms.store((self.queued / 48) as u64, Ordering::Release);
        }

        /// How long until the queue may send again.
        fn wake(&self) -> Option<Duration> {
            if self.queue.is_empty() {
                return None;
            }
            let c = self.clock?;
            let due = (self.sent_bytes as f64 / 48.0 - f64::from(self.lead_ms) + 100.0).max(0.0);
            let ms_left = due - c.elapsed().as_secs_f64() * 1000.0;
            Some(Duration::from_secs_f64(ms_left.max(1.0) / 1000.0))
        }

        /// Drop the turn. A confirmed turn that said something stays in the conversation.
        fn end_turn(&mut self, interrupted: bool) {
            let Some(t) = self.turn.take() else { return };
            t.cancel.store(true, Ordering::Release);
            self.shared.active.store(false, Ordering::Release);
            self.queue.clear();
            self.queued = 0;
            self.clock = None;
            self.sent_bytes = 0;
            self.shared.queued_ms.store(0, Ordering::Release);
            if !t.confirmed || t.user.is_empty() {
                return;
            }
            let spoken = match t.audio_idx {
                Some(i) => t.clauses[..=i.min(t.clauses.len() - 1)].join(" "),
                None => String::new(),
            };
            self.history.push(("user".into(), t.user.clone()));
            let reply = if interrupted { spoken } else { t.clauses.join(" ") };
            if !reply.is_empty() {
                self.history.push(("assistant".into(), reply));
            }
        }

        fn finish_if_done(&mut self) {
            let Some(t) = self.turn.as_ref() else { return };
            if !(t.llm_done && t.tts_done >= t.clauses.len() && t.confirmed && self.queue.is_empty()) {
                return;
            }
            let t = self.turn.as_ref().unwrap();
            let secs = t.audio_bytes as f64 / (2.0 * f64::from(OUT_RATE));
            let m = json!({"type": "metrics", "turn": t.id,
                "stt_ms": t.stt_ms, "llm_first_clause_ms": t.first_clause_ms, "tts_first_audio_ms": t.tts_first_ms,
                "first_audio_ms": t.first_audio_ms, "first_byte_after_end_ms": t.first_byte_ms,
                "turn_ms": ms(t.t_start.elapsed()), "reply_tokens": t.tokens, "reply_seconds": (secs * 100.0).round() / 100.0});
            let speaking = t.audio_idx.is_some();
            let text = t.clauses.join(" ");
            let tid = t.id;
            if speaking {
                self.send(json!({"type": "speaking_end", "turn": tid}));
            }
            self.send(json!({"type": "reply_done", "turn": tid, "text": text}));
            self.send(m);
            self.end_turn(false);
        }

        fn speak(&mut self, clause: String) {
            let t = self.turn.as_mut().unwrap();
            let idx = t.clauses.len();
            t.clauses.push(clause.clone());
            if t.first_clause_ms.is_none() {
                t.first_clause_ms = t.t_llm.map(|s| ms(s.elapsed()));
                t.t_tts = Some(Instant::now());
            }
            let job = TtsJob { turn: t.id, idx, text: clause, voice: self.set.voice.clone(), language: self.set.language.clone(),
                speed: self.set.speed, cancel: t.cancel.clone(), tx: self.tx.clone() };
            let _ = self.tts.send(job);
        }

        fn event(&mut self, ev: Ev) -> bool {
            match ev {
                Ev::Client(c) => return self.client(c),
                Ev::Stt { turn, text } => {
                    let Some(t) = self.turn.as_mut().filter(|t| t.id == turn) else { return true };
                    t.stt_ms = Some(ms(t.t_start.elapsed()));
                    let text = text.trim().to_string();
                    if !text.chars().any(char::is_alphanumeric) {
                        let confirmed = t.confirmed;
                        if confirmed {
                            self.end_turn(false);
                        } else {
                            t.heard = false;
                        }
                        return true;
                    }
                    t.user = text.clone();
                    t.heard = true;
                    t.t_llm = Some(Instant::now());
                    let (id, cancel) = (t.id, t.cancel.clone());
                    self.send(json!({"type": "transcript", "final": true, "turn": id, "text": text}));
                    let mut turns = self.history.clone();
                    turns.push(("user".into(), text));
                    let reset = std::mem::take(&mut self.reset_llm);
                    let _ = self.llm.send(LlmJob { turn: id, system: self.set.system.clone(), turns, reset, cancel, tx: self.tx.clone() });
                }
                Ev::LlmText { turn, piece } => {
                    let Some(t) = self.turn.as_mut().filter(|t| t.id == turn) else { return true };
                    t.reply.push_str(&piece);
                    let ready = t.splitter.push(&piece);
                    let id = t.id;
                    self.send(json!({"type": "reply_text", "turn": id, "delta": piece}));
                    for c in ready {
                        self.speak(c);
                    }
                }
                Ev::LlmDone { turn, tokens, trimmed, error } => {
                    let Some(t) = self.turn.as_mut().filter(|t| t.id == turn) else { return true };
                    t.tokens = tokens;
                    t.llm_done = true;
                    let rest = t.splitter.finish();
                    if trimmed > 0 {
                        let n = (trimmed * 2).min(self.history.len());
                        self.history.drain(..n);
                    }
                    if let Some(msg) = error {
                        self.send(json!({"type": "error", "turn": turn, "message": msg}));
                    }
                    if let Some(c) = rest {
                        self.speak(c);
                    }
                    self.finish_if_done();
                }
                Ev::Audio { turn, idx, pcm } => {
                    let Some(t) = self.turn.as_mut().filter(|t| t.id == turn) else { return true };
                    if t.first_audio_ms.is_none() {
                        t.first_audio_ms = Some(ms(t.t_start.elapsed()));
                        t.tts_first_ms = t.t_tts.map(|s| ms(s.elapsed()));
                    }
                    t.audio_idx = Some(t.audio_idx.map_or(idx, |a| a.max(idx)));
                    t.audio_bytes += pcm.len();
                    if !t.confirmed {
                        if t.audio_bytes == pcm.len() {
                            t.held.push(Held::Text(json!({"type": "speaking_start", "turn": turn})));
                        }
                        t.held.push(Held::Audio(pcm));
                        return true;
                    }
                    let first = t.audio_bytes == pcm.len();
                    if first {
                        self.shared.out.text(&json!({"type": "speaking_start", "turn": turn}));
                    }
                    self.enqueue(pcm);
                    self.pump();
                }
                Ev::TtsDone { turn, idx: _, error } => {
                    let Some(t) = self.turn.as_mut().filter(|t| t.id == turn) else { return true };
                    t.tts_done += 1;
                    if let Some(msg) = error {
                        self.send(json!({"type": "error", "turn": turn, "message": msg}));
                    }
                    self.finish_if_done();
                }
                Ev::Fail { turn, msg } => {
                    if self.turn.as_ref().is_some_and(|t| t.id == turn) {
                        self.send(json!({"type": "error", "turn": turn, "message": msg}));
                        self.end_turn(false);
                    }
                }
            }
            true
        }

        /// False when the connection is over.
        fn client(&mut self, c: Client) -> bool {
            match c {
                Client::Start(v) => {
                    let s = &mut self.set;
                    if let Some(x) = v["system"].as_str() { s.system = x.to_string(); }
                    if let Some(x) = v["voice"].as_str() { s.voice = Some(x.to_string()); }
                    if let Some(x) = v["language"].as_str() { s.language = Some(x.to_string()); }
                    if let Some(x) = v["stt_language"].as_str() { s.stt_language = Some(x.to_string()); }
                    if let Some(x) = v["speed"].as_f64() { s.speed = x as f32; }
                    self.history.clear();
                    self.reset_llm = true;
                }
                Client::Speech => {
                    // Speech over a confirmed turn: the reader has already stopped the audio.
                    if self.turn.as_ref().is_some_and(|t| t.confirmed) {
                        self.end_turn(true);
                    }
                }
                Client::Early(pcm, at) => {
                    if self.turn.is_none() {
                        self.begin(Some(pcm), None, false, at);
                    }
                }
                Client::Resumed => {
                    if self.turn.as_ref().is_some_and(|t| !t.confirmed) {
                        self.end_turn(false);
                    }
                }
                Client::End { pcm, epoch, at, forced: _ } => {
                    if epoch != self.shared.epoch.load(Ordering::Acquire) {
                        return true;
                    }
                    match (&self.turn, pcm) {
                        (Some(t), _) if !t.confirmed => self.confirm(at),
                        (Some(_), _) => {}
                        (None, Some(pcm)) => self.begin(Some(pcm), None, true, at),
                        (None, None) => {}
                    }
                    self.finish_if_done();
                }
                Client::Say(text, epoch) => {
                    if epoch == self.shared.epoch.load(Ordering::Acquire) && self.turn.is_none() {
                        self.begin(None, Some(text), true, Instant::now());
                    }
                }
                Client::Reset => {
                    self.history.clear();
                    self.reset_llm = true;
                }
                Client::Close => return false,
            }
            true
        }
    }

    // ---- the connection ---------------------------------------------------------------------

    struct Read {
        shared: Arc<Shared>,
        tx: Sender<Ev>,
        ep: endpoint::Endpointer,
        opts: (u32, u32, u32),
        started: bool,
        bytes: u64,
    }

    impl Read {
        fn configure(&mut self, v: &Value) {
            let rate = v["sample_rate"].as_u64().map_or(16_000, |r| r.clamp(8_000, 48_000) as u32);
            let (s, e, st) = self.opts;
            let pick = |k: &str, d: u32| v[k].as_u64().map_or(d, |x| x.clamp(0, 5_000) as u32);
            self.ep = endpoint::Endpointer::new(endpoint::Config::new(rate, pick("silence_ms", s).max(100), pick("early_ms", e), pick("start_ms", st)));
            self.started = true;
        }

        fn resample(&self, x: Vec<f32>) -> Vec<f32> {
            super::super::transcribe::wav::resample(&x, self.ep.rate(), STT_RATE)
        }

        fn audio(&mut self, bytes: &[u8]) {
            let arrived = Instant::now();
            self.bytes += bytes.len() as u64;
            for e in self.ep.push(&samples_of(bytes)) {
                match e {
                    endpoint::Event::Start => {
                        if self.shared.active.load(Ordering::Acquire) {
                            self.shared.interrupt(arrived, self.opts.2);
                        }
                        let _ = self.tx.send(Ev::Client(Client::Speech));
                    }
                    endpoint::Event::Early => {
                        let snap = self.ep.snapshot();
                        let pcm = self.resample(snap);
                        let _ = self.tx.send(Ev::Client(Client::Early(pcm, arrived)));
                    }
                    endpoint::Event::Resumed => drop(self.tx.send(Ev::Client(Client::Resumed))),
                    endpoint::Event::End => self.end(arrived, false),
                    endpoint::Event::Dropped => {}
                }
            }
        }

        fn end(&mut self, at: Instant, forced: bool) {
            let taken = self.ep.take();
            let pcm = self.resample(taken);
            let epoch = self.shared.epoch.load(Ordering::Acquire);
            self.shared.active.store(true, Ordering::Release);
            let _ = self.tx.send(Ev::Client(Client::End { pcm: Some(pcm), epoch, at, forced }));
        }

        fn text(&mut self, s: &str) -> bool {
            let Ok(v) = serde_json::from_str::<Value>(s) else {
                self.shared.out.text(&json!({"type": "error", "message": "a text frame is a JSON object"}));
                return true;
            };
            match v["type"].as_str() {
                Some("start") => {
                    self.configure(&v);
                    let _ = self.tx.send(Ev::Client(Client::Start(v)));
                    self.shared.out.text(&json!({"type": "ready", "input_rate": self.ep.rate(), "output_rate": OUT_RATE}));
                }
                Some("end_of_speech") => {
                    if !self.started {
                        self.configure(&json!({}));
                    }
                    if self.ep.force_end().is_some() {
                        self.end(Instant::now(), true);
                    }
                }
                Some("text") => {
                    if let Some(t) = v["text"].as_str() {
                        let epoch = self.shared.epoch.load(Ordering::Acquire);
                        self.shared.active.store(true, Ordering::Release);
                        let _ = self.tx.send(Ev::Client(Client::Say(t.to_string(), epoch)));
                    }
                }
                Some("reset") => drop(self.tx.send(Ev::Client(Client::Reset))),
                _ => drop(self.shared.out.text(&json!({"type": "error", "message": "unknown message type"}))),
            }
            true
        }
    }

    fn reader_thread(conn: Conn, shared: Arc<Shared>, tx: Sender<Ev>, opts: (u32, u32, u32)) {
        let mut rd = Read { ep: endpoint::Endpointer::new(endpoint::Config::new(16_000, opts.0, opts.1, opts.2)), shared, tx, opts, started: false, bytes: 0 };
        let mut ws = ws::Reader::new(BufReader::with_capacity(16 << 10, conn));
        loop {
            match ws.next() {
                Ok(ws::Msg::Binary(b)) => {
                    if !rd.started {
                        rd.configure(&json!({}));
                    }
                    rd.audio(&b);
                }
                Ok(ws::Msg::Text(s)) => {
                    rd.text(&s);
                }
                Ok(ws::Msg::Ping(p)) => rd.shared.out.raw(&ws::frame(ws::PONG, &p)),
                Ok(ws::Msg::Pong(_)) => {}
                Ok(ws::Msg::Close(_)) => {
                    rd.shared.out.raw(&ws::close_frame(1000));
                    break;
                }
                Err(e) => {
                    rd.shared.out.raw(&ws::close_frame(if e.kind() == std::io::ErrorKind::InvalidData { 1002 } else { 1011 }));
                    break;
                }
            }
        }
        let _ = rd.tx.send(Ev::Client(Client::Close));
    }

    fn session(mut conn: Conn, key: &str, defaults: (u32, u32, u32), stt: &Sender<SttJob>, llm: &Sender<LlmJob>, tts: &Sender<TtsJob>,
               opts_language: Option<String>, served: u64, lead_ms: u32) {
        if conn.write_all(&ws::handshake_response(key)).and_then(|_| conn.flush()).is_err() {
            return;
        }
        let _ = conn.set_nodelay(true);
        let _ = conn.set_read_timeout(Some(Duration::from_secs(300)));
        let (Ok(reader_conn), Ok(closer)) = (conn.try_clone(), conn.try_clone()) else { return };
        let shared = Arc::new(Shared {
            out: Out { conn: Mutex::new(conn), last_audio: Mutex::new(None) },
            cancel: Mutex::new(Arc::new(AtomicBool::new(false))),
            active: AtomicBool::new(false),
            epoch: AtomicU64::new(0),
            queued_ms: AtomicU64::new(0),
        });
        let (tx, rx) = channel::<Ev>();
        let reader = {
            let (s, t) = (shared.clone(), tx.clone());
            std::thread::spawn(move || reader_thread(reader_conn, s, t, defaults))
        };
        let mut s = Session {
            shared: shared.clone(), stt, llm, tts, tx,
            set: Settings { system: DEFAULT_SYSTEM.into(), voice: None, language: None, stt_language: opts_language, speed: 1.0 },
            history: Vec::new(), turn: None, next_turn: 0, reset_llm: true, served,
            queue: Default::default(), queued: 0, clock: None, sent_bytes: 0, lead_ms,
        };
        let _ = s.served;
        shared.out.text(&json!({"type": "ready", "input_rate": 16000, "output_rate": OUT_RATE, "format": "pcm_s16le"}));
        loop {
            let ev = match s.wake() {
                Some(d) => match rx.recv_timeout(d) {
                    Ok(ev) => Some(ev),
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => None,
                    Err(_) => break,
                },
                None => match rx.recv() {
                    Ok(ev) => Some(ev),
                    Err(_) => break,
                },
            };
            if let Some(ev) = ev {
                if !s.event(ev) {
                    break;
                }
            }
            s.pump();
            s.finish_if_done();
        }
        s.end_turn(true);
        closer.shutdown();
        let _ = reader.join();
    }

    // ---- the language model, on the thread that loaded it -------------------------------

    fn llm_loop(jobs: Receiver<LlmJob>, model: &dyn ojas_core::Model, bpe: &ojas_tokenize::Bpe, info: &crate::backend::ModelInfo, max_tokens: usize) {
        use ojas_infer::{EngineCore, SampleOpts};
        let (primary, secondary) = super::super::stop_ids(bpe, info);
        let mut core = EngineCore::new(model);
        core.eog = info.eog.clone();
        core.eos = primary;
        let stops: Vec<u32> = info.eog.iter().copied().chain(primary).chain(secondary).collect();
        let think_off = info.arch.starts_with("qwen3");
        let sampling = SampleOpts { temperature: 0.6, top_p: 0.9, top_k: 40, repeat_penalty: 1.05, repeat_window: 64, seed: 7 };
        let budget = info.context.saturating_sub(max_tokens + 16);
        for job in jobs {
            if job.cancel.load(Ordering::Acquire) {
                let _ = job.tx.send(Ev::LlmDone { turn: job.turn, tokens: 0, trimmed: 0, error: None });
                continue;
            }
            let mut turns = job.turns.clone();
            let mut trimmed = 0;
            let ids = loop {
                let mut text = ojas_tokenize::chat_transcript(&info.arch, &job.system, &turns);
                if think_off {
                    text.push_str("<think>\n\n</think>\n\n");
                }
                let ids: Vec<u32> = bpe.encode(&text).into_iter().map(|v| v as u32).collect();
                if ids.len() <= budget || turns.len() <= 1 {
                    break ids;
                }
                let drop = 2.min(turns.len() - 1);
                turns.drain(..drop);
                trimmed += drop / 2 + drop % 2;
            };
            if ids.len() > budget {
                let _ = job.tx.send(Ev::LlmDone { turn: job.turn, tokens: 0, trimmed, error: Some("the conversation does not fit the model's context".into()) });
                continue;
            }
            if job.reset {
                model.reset_session();
            }
            model.set_prefix_reuse(true);
            model.set_prefix_marks(&[]);
            model.set_prefix_docs(&[], true);
            let mut pending: Vec<u8> = Vec::new();
            let mut n = 0usize;
            let gen = core.generate_ex(&ids, max_tokens, Some(&sampling), None, &mut |_, _| {}, &mut |t| {
                if job.cancel.load(Ordering::Acquire) {
                    return false;
                }
                if stops.contains(&t) {
                    return true;
                }
                n += 1;
                pending.extend(bpe.decode_bytes(t as usize));
                let valid = match std::str::from_utf8(&pending) {
                    Ok(s) => s.len(),
                    Err(e) => e.valid_up_to(),
                };
                if valid > 0 {
                    let piece = String::from_utf8_lossy(&pending[..valid]).into_owned();
                    pending.drain(..valid);
                    if job.tx.send(Ev::LlmText { turn: job.turn, piece }).is_err() {
                        return false;
                    }
                }
                true
            });
            let _ = gen;
            let _ = job.tx.send(Ev::LlmDone { turn: job.turn, tokens: n, trimmed, error: None });
        }
    }

    pub(crate) fn serve(model: &str, opts: &RunOpts, context: usize, front: Front, loading: Loading) -> Result<()> {
        use crate::backend::with_model;
        let stt_path = opts.voice_stt.clone().context("--voice-stt: the speech model file")?;
        let tts_path = opts.voice_tts.clone().context("--voice-tts: the text to speech directory")?;
        anyhow::ensure!(front.tls.is_none(), "the voice route does not run over TLS here: terminate TLS in front of it");
        let t0 = Instant::now();
        let mut loads: Vec<(String, f64, Option<u64>)> = Vec::new();

        let (stt_tx, stt_rx) = channel::<SttJob>();
        let (ready_tx, ready_rx) = channel();
        let language = opts.voice_language.clone();
        let sp = stt_path.clone();
        std::thread::Builder::new().name("voice-stt".into()).spawn(move || listener_thread(sp, language, ready_tx, stt_rx))?;
        let secs = ready_rx.recv().context("the speech model thread ended")??;
        loads.push(("speech to text".into(), secs, own_vram_mb()));
        eprintln!("  speech to text loaded and warm in {secs:.1}s ({} MiB on the card so far)", loads[0].2.unwrap_or(0));

        let (tts_tx, tts_rx) = channel::<TtsJob>();
        let (ready_tx, ready_rx) = channel();
        let (o, tp) = (opts.clone(), tts_path.clone());
        std::thread::Builder::new().name("voice-tts".into()).spawn(move || speaker_thread(tp, o, ready_tx, tts_rx))?;
        let secs = ready_rx.recv().context("the text to speech thread ended")??;
        loads.push(("text to speech".into(), secs, own_vram_mb()));
        eprintln!("  text to speech loaded and warm in {secs:.1}s ({} MiB on the card so far)", loads[1].2.unwrap_or(0));

        let (llm_tx, llm_rx) = channel::<LlmJob>();
        let defaults = (opts.voice_silence_ms, opts.voice_early_ms, opts.voice_start_ms);
        let max_tokens = opts.voice_max_tokens.max(8);
        let lead = opts.voice_lead_ms;
        let language = opts.voice_language.clone();
        with_model(model, opts.device, context, opts.precision, |m, bpe, info| {
            // One short answer first: records the decode graph and fills the caches.
            {
                let (tx, rx) = channel();
                let (jtx, jrx) = channel();
                jtx.send(LlmJob { turn: 0, system: DEFAULT_SYSTEM.into(), turns: vec![("user".into(), "Say hello.".into())], reset: true,
                    cancel: Arc::new(AtomicBool::new(false)), tx: tx.clone() }).ok();
                jtx.send(LlmJob { turn: 0, system: DEFAULT_SYSTEM.into(), turns: vec![("user".into(), "Say hello to me.".into())], reset: true,
                    cancel: Arc::new(AtomicBool::new(false)), tx }).ok();
                drop(jtx);
                llm_loop(jrx, m, bpe, info, 12);
                drop(rx);
            }
            let ram = own_vram_mb();
            eprintln!("  {} | {} | ctx {} | warm ({} MiB on the card in all)", info.arch, info.backend, info.context, ram.unwrap_or(0));
            eprintln!("  voice route on {}: GET /v1/voice (WebSocket) | end of speech {} ms{} | up in {:.1}s | host RSS {:.0} MiB",
                front.url(), defaults.0, if defaults.1 > 0 { format!(", early start at {} ms", defaults.1) } else { String::new() },
                t0.elapsed().as_secs_f64(), rss_mb());
            let props = json!({"kind": "voice", "llm": info.arch, "context": info.context, "input_rates": [8000, 16000],
                "output_rate": OUT_RATE, "silence_ms": defaults.0, "early_ms": defaults.1, "vram_mib": ram,
                "stages": loads.iter().map(|(n, s, v)| json!({"stage": n, "load_seconds": s, "vram_mib_after": v})).collect::<Vec<_>>()});
            loading.finish();
            super::super::drain_on_sigterm(Duration::from_secs_f64(opts.drain_secs.max(0.0)));
            let busy = AtomicBool::new(false);
            let served = AtomicU64::new(0);
            let (tx, rx) = channel();
            std::thread::scope(|scope| {
                let front = &front;
                scope.spawn(move || super::super::accept_each(front, scope, Some, tx));
                let (stt, tts) = (&stt_tx, &tts_tx);
                let (busy, served, props, language) = (&busy, &served, &props, &language);
                let lead = lead;
                scope.spawn(move || {
                    for ((mut conn, req, path), _ticket) in rx {
                        route(&mut conn, &req, &path, props);
                        if (req.method.as_str(), path.as_str()) != ("GET", "/v1/voice") {
                            continue;
                        }
                        let Some(key) = req.ws_key.clone() else {
                            super::super::send_err(&mut conn, "426 Upgrade Required", "this route is a WebSocket: GET /v1/voice with an upgrade");
                            continue;
                        };
                        if busy.swap(true, Ordering::AcqRel) {
                            super::super::send_err(&mut conn, "503 Service Unavailable", "a voice session is already open");
                            continue;
                        }
                        let (stt, tts, llm, language) = (stt.clone(), tts.clone(), llm_tx.clone(), language.clone());
                        scope.spawn(move || {
                            let n = served.fetch_add(1, Ordering::AcqRel) + 1;
                            session(conn, &key, defaults, &stt, &llm, &tts, language, n, lead);
                            busy.store(false, Ordering::Release);
                        });
                    }
                });
                llm_loop(llm_rx, m, bpe, info, max_tokens);
            });
            Ok(())
        })
    }

    /// The routes that are not the voice socket.
    fn route(conn: &mut Conn, req: &Request, path: &str, props: &Value) {
        use super::super::{health, ready, send_err, send_json};
        match (req.method.as_str(), path) {
            ("GET", "/health") => health(conn),
            ("GET", "/ready") => ready(conn),
            ("GET", "/props") => send_json(conn, "200 OK", props),
            ("GET", "/v1/voice") => {}
            _ => send_err(conn, "404 Not Found", &format!("no route for {} {}", req.method, path)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all(pieces: &[&str]) -> Vec<String> {
        let mut s = Splitter::new();
        let mut out: Vec<String> = pieces.iter().flat_map(|p| s.push(p)).collect();
        out.extend(s.finish());
        out
    }

    #[test]
    fn a_reply_is_cut_at_stops_once_a_few_words_are_in() {
        let out = all(&["Sure, I can ", "help with that. ", "First, open the ", "settings and tap ", "the first item, then wait."]);
        assert_eq!(out, vec!["Sure, I can help with that.", "First, open the settings and tap the first item,", "then wait."]);
    }

    #[test]
    fn the_first_piece_comes_early_and_later_ones_wait_for_more_words() {
        let mut s = Splitter::new();
        assert!(s.push("Well, ").is_empty());
        assert_eq!(s.push("one moment, then "), vec!["Well, one moment,"]);
        assert!(s.push("a short one, ").is_empty());
    }

    #[test]
    fn numbers_and_abbreviations_in_one_word_stay_whole() {
        assert_eq!(all(&["It costs 3.5 dollars, roughly. ", "Okay then."]), vec!["It costs 3.5 dollars,", "roughly. Okay then."]);
    }

    #[test]
    fn a_stop_at_the_very_end_waits_for_the_next_character_or_the_finish() {
        let mut s = Splitter::new();
        assert!(s.push("That is all.").is_empty());
        assert_eq!(s.finish().as_deref(), Some("That is all."));
        assert_eq!(s.finish(), None);
    }

    #[test]
    fn a_long_run_without_a_stop_is_cut_at_a_space() {
        let words = vec!["word"; 40].join(" ");
        let out = all(&[&words]);
        assert!(out.len() >= 2 && out.iter().all(|c| c.split_whitespace().count() <= 24), "{out:?}");
    }

    #[test]
    fn danda_and_question_marks_end_a_piece() {
        assert_eq!(all(&["\u{0928}\u{092E}\u{0938}\u{094D}\u{0924}\u{0947} \u{0906}\u{092A} \u{0915}\u{0948}\u{0938}\u{0947} \u{0939}\u{0948}\u{0902}? ", "Fine."]).len(), 2);
    }

    #[test]
    fn markup_and_pictographs_are_not_spoken() {
        assert_eq!(speakable("**Hello** there \u{1F600}!"), "Hello there !");
        assert_eq!(speakable("<think>hmm</think>Okay."), "Okay.");
        assert_eq!(speakable("<think>never closed"), "");
        assert_eq!(speakable("*** ---"), "");
    }

    #[test]
    fn pcm_survives_the_trip_to_bytes_and_back() {
        let b = pcm16_le(&[0.0, 1.0, -1.0, 2.0]);
        assert_eq!(samples_of(&b), vec![0, 32767, -32767, 32767]);
        assert_eq!(samples_of(&b[..b.len() - 1]).len(), 3);
    }
}
