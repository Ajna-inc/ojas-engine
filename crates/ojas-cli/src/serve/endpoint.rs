//! Where an utterance begins and ends in a stream of 16-bit PCM: frame energy against a
//! noise floor that follows the line, a few frames of speech to open an utterance, and
//! a stretch of silence to close it.
//!
//! An optional earlier mark (`early_ms` of silence) lets the caller start work on the
//! utterance before the closing silence has run out; if speech comes back first, the
//! mark is withdrawn.

/// The loudest noise floor followed, RMS: louder is taken for speech.
const NOISE_CAP: f32 = 0.03;

/// Frame length, ms.
const FRAME_MS: usize = 20;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Config {
    pub rate: u32,
    /// Silence that ends an utterance.
    pub silence_ms: u32,
    /// Silence at which `Event::Early` is given; 0 for never.
    pub early_ms: u32,
    /// Speech that opens an utterance.
    pub start_ms: u32,
    /// Less speech than this in an utterance is a click or a cough, and dropped.
    pub min_speech_ms: u32,
    /// An utterance is cut at this length.
    pub max_ms: u32,
    /// Audio kept from before the opening, so the first word is whole.
    pub preroll_ms: u32,
    /// Frame energy (RMS, full scale 1) below which nothing is speech.
    pub floor: f32,
    /// How far above the noise floor a frame must be.
    pub ratio: f32,
}

impl Config {
    pub(crate) fn new(rate: u32, silence_ms: u32, early_ms: u32, start_ms: u32) -> Config {
        Config { rate, silence_ms, early_ms, start_ms, min_speech_ms: 120, max_ms: 28_000, preroll_ms: 300, floor: 0.008, ratio: 3.0 }
    }
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(crate) enum Event {
    /// Speech began.
    Start,
    /// The early mark passed in silence.
    Early,
    /// Speech came back after `Early`.
    Resumed,
    /// The utterance ended; `Endpointer::take` has its audio.
    End,
    /// Too little speech for an utterance; nothing to take.
    Dropped,
}

pub(crate) struct Endpointer {
    cfg: Config,
    frame: usize,
    pending: Vec<f32>,
    /// Audio of the utterance so far, or the preroll while idle.
    buf: Vec<f32>,
    speaking: bool,
    voiced_run: usize,
    silent: usize,
    voiced: usize,
    early_given: bool,
    noise: f32,
    /// Energy of the latest frames, for the floor.
    recent: std::collections::VecDeque<f32>,
    /// Samples of `buf` up to and including the last voiced frame.
    last_voiced: usize,
    /// The audio of an utterance that has ended, until it is taken.
    ended: Option<Vec<f32>>,
}

fn rms(x: &[f32]) -> f32 {
    (x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32).sqrt()
}

impl Endpointer {
    pub(crate) fn new(cfg: Config) -> Endpointer {
        let frame = cfg.rate as usize * FRAME_MS / 1000;
        Endpointer { cfg, frame, pending: Vec::new(), buf: Vec::new(), speaking: false, voiced_run: 0, silent: 0, voiced: 0,
            early_given: false, noise: cfg.floor / cfg.ratio, recent: Default::default(), last_voiced: 0, ended: None }
    }

    pub(crate) fn rate(&self) -> u32 {
        self.cfg.rate
    }

    pub(crate) fn speaking(&self) -> bool {
        self.speaking
    }

    /// Feed samples; the events they cause, in order.
    pub(crate) fn push(&mut self, pcm: &[i16]) -> Vec<Event> {
        self.pending.extend(pcm.iter().map(|&s| f32::from(s) / 32768.0));
        let mut events = Vec::new();
        let mut at = 0;
        while self.pending.len() - at >= self.frame {
            let f: Vec<f32> = self.pending[at..at + self.frame].to_vec();
            at += self.frame;
            self.frame_in(&f, &mut events);
        }
        self.pending.drain(..at);
        events
    }

    fn frame_in(&mut self, f: &[f32], events: &mut Vec<Event>) {
        let e = rms(f);
        let thr = self.cfg.floor.max(self.noise * self.cfg.ratio);
        let voiced = e > thr;
        // The floor is a low percentile of the last two seconds, so a noise that never stops
        // becomes the floor and speech, which has gaps, does not.
        self.recent.push_back(e);
        if self.recent.len() > 100 {
            self.recent.pop_front();
        }
        if self.recent.len() >= 10 {
            let mut v: Vec<f32> = self.recent.iter().copied().collect();
            v.sort_by(f32::total_cmp);
            self.noise = v[v.len() / 5].min(NOISE_CAP);
        }
        let frame_ms = FRAME_MS as u32;
        if !self.speaking {
            self.buf.extend_from_slice(f);
            let keep = (self.cfg.preroll_ms as usize * self.cfg.rate as usize / 1000).max(self.frame);
            self.voiced_run = if voiced { self.voiced_run + 1 } else { 0 };
            if self.voiced_run as u32 * frame_ms >= self.cfg.start_ms.max(frame_ms) {
                self.speaking = true;
                self.silent = 0;
                self.voiced = self.voiced_run;
                self.early_given = false;
                self.last_voiced = self.buf.len();
                events.push(Event::Start);
            } else if self.buf.len() > keep {
                let cut = self.buf.len() - keep;
                self.buf.drain(..cut);
            }
            return;
        }
        self.buf.extend_from_slice(f);
        if voiced {
            self.voiced += 1;
            self.voiced_run += 1;
            self.silent = 0;
            self.last_voiced = self.buf.len();
            if self.early_given && self.voiced_run >= 2 {
                self.early_given = false;
                events.push(Event::Resumed);
            }
        } else {
            self.voiced_run = 0;
            self.silent += 1;
            let quiet = self.silent as u32 * frame_ms;
            if self.cfg.early_ms > 0 && !self.early_given && quiet >= self.cfg.early_ms && quiet < self.cfg.silence_ms {
                self.early_given = true;
                events.push(Event::Early);
            }
            if quiet >= self.cfg.silence_ms {
                self.finish(events);
                return;
            }
        }
        if self.buf.len() as u64 * 1000 >= u64::from(self.cfg.max_ms) * u64::from(self.cfg.rate) {
            self.finish(events);
        }
    }

    fn finish(&mut self, events: &mut Vec<Event>) {
        let enough = self.voiced as u32 * FRAME_MS as u32 >= self.cfg.min_speech_ms;
        self.speaking = false;
        self.voiced_run = 0;
        if enough {
            self.ended = Some(self.snapshot());
            self.buf.clear();
            self.last_voiced = 0;
            events.push(Event::End);
        } else {
            self.buf.clear();
            self.last_voiced = 0;
            events.push(Event::Dropped);
        }
        self.early_given = false;
    }

    /// The utterance's audio so far (preroll to the last speech and a little after), as it
    /// stands: for work begun at `Early`.
    pub(crate) fn snapshot(&self) -> Vec<f32> {
        let tail = self.cfg.rate as usize / 8;
        let end = (self.last_voiced + tail).min(self.buf.len());
        self.buf[..end].to_vec()
    }

    /// The utterance's audio, ending the utterance: the next speech starts a new one.
    pub(crate) fn take(&mut self) -> Vec<f32> {
        if let Some(done) = self.ended.take() {
            return done;
        }
        let out = self.snapshot();
        self.buf.clear();
        self.last_voiced = 0;
        self.voiced = 0;
        out
    }

    /// Close the utterance now, as the client asked: `End` if there was speech.
    pub(crate) fn force_end(&mut self) -> Option<Event> {
        if !self.speaking {
            return None;
        }
        let mut ev = Vec::new();
        self.finish(&mut ev);
        ev.pop()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 8000;

    /// A tone at the given amplitude, `ms` long.
    fn tone(ms: usize, amp: f32) -> Vec<i16> {
        (0..ms * RATE as usize / 1000).map(|i| ((i as f32 * 0.35).sin() * amp * 32767.0) as i16).collect()
    }

    fn hiss(ms: usize, amp: f32) -> Vec<i16> {
        let mut s = 12345u32;
        (0..ms * RATE as usize / 1000).map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (((s >> 16) as f32 / 32768.0 - 1.0) * amp * 32767.0) as i16
        }).collect()
    }

    fn run(ep: &mut Endpointer, parts: &[Vec<i16>]) -> Vec<Event> {
        parts.iter().flat_map(|p| ep.push(p)).collect()
    }

    #[test]
    fn speech_then_silence_gives_start_and_end_with_the_speech_between() {
        let mut ep = Endpointer::new(Config::new(RATE, 400, 0, 60));
        let ev = run(&mut ep, &[hiss(500, 0.002), tone(800, 0.3), hiss(600, 0.002)]);
        assert_eq!(ev, vec![Event::Start, Event::End]);
        let a = ep.take();
        let secs = a.len() as f32 / RATE as f32;
        assert!((0.9..1.3).contains(&secs), "preroll, the speech and a short tail: {secs}");
        assert!(!ep.speaking());
    }

    #[test]
    fn the_end_waits_for_the_whole_silence_and_a_pause_shorter_than_it_does_not_end() {
        let mut ep = Endpointer::new(Config::new(RATE, 400, 0, 60));
        let ev = run(&mut ep, &[tone(600, 0.3), hiss(300, 0.002), tone(600, 0.3), hiss(380, 0.002)]);
        assert_eq!(ev, vec![Event::Start]);
        assert_eq!(ep.push(&hiss(60, 0.002)), vec![Event::End]);
    }

    #[test]
    fn a_click_is_dropped() {
        let mut ep = Endpointer::new(Config::new(RATE, 300, 0, 40));
        let ev = run(&mut ep, &[hiss(200, 0.002), tone(60, 0.4), hiss(600, 0.002)]);
        assert_eq!(ev, vec![Event::Start, Event::Dropped]);
    }

    #[test]
    fn the_early_mark_comes_once_and_speech_after_it_withdraws_it() {
        let mut ep = Endpointer::new(Config::new(RATE, 400, 200, 60));
        let ev = run(&mut ep, &[tone(500, 0.3), hiss(260, 0.002)]);
        assert_eq!(ev, vec![Event::Start, Event::Early]);
        assert_eq!(ep.push(&tone(200, 0.3)), vec![Event::Resumed]);
        let ev = run(&mut ep, &[hiss(500, 0.002)]);
        assert_eq!(ev, vec![Event::Early, Event::End]);
    }

    #[test]
    fn steady_noise_is_not_speech_once_the_floor_has_followed_it() {
        let mut ep = Endpointer::new(Config::new(RATE, 400, 0, 60));
        // noise at -30 dBFS: above the fixed floor, so the first frames count until the floor catches up
        let noise = hiss(3000, 0.04);
        let ev = ep.push(&noise);
        assert!(ev.iter().filter(|e| **e == Event::Start).count() <= 1);
        let ev = run(&mut ep, &[tone(600, 0.6), hiss(700, 0.04)]);
        assert!(ev.contains(&Event::End), "speech well above the noise ends an utterance: {ev:?}");
    }

    #[test]
    fn a_long_utterance_is_cut_and_a_forced_end_closes_the_one_open() {
        let mut cfg = Config::new(RATE, 400, 0, 60);
        cfg.max_ms = 1000;
        let mut ep = Endpointer::new(cfg);
        assert!(ep.push(&tone(1500, 0.3)).contains(&Event::End));
        let mut ep = Endpointer::new(Config::new(RATE, 400, 0, 60));
        assert_eq!(ep.force_end(), None);
        ep.push(&tone(500, 0.3));
        assert_eq!(ep.force_end(), Some(Event::End));
        assert!(!ep.take().is_empty());
    }

    #[test]
    fn samples_split_across_calls_make_the_same_frames() {
        let audio = [hiss(300, 0.002), tone(700, 0.3), hiss(600, 0.002)].concat();
        let mut whole = Endpointer::new(Config::new(RATE, 400, 0, 60));
        let a = whole.push(&audio);
        let mut split = Endpointer::new(Config::new(RATE, 400, 0, 60));
        let b: Vec<Event> = audio.chunks(37).flat_map(|c| split.push(c)).collect();
        assert_eq!(a, b);
    }
}
