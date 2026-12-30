//! Several generations at once, through the model's sequence slots.
//!
//! Each request holds one slot from admission to its last token. A step admits
//! waiting requests into free slots, processes one chunk of one prompt, then decodes
//! one token for every slot that is generating, all of them in one `decode_slots`
//! pass that reads the weights once. Prompt chunks and decode steps alternate, so a
//! long new prompt delays the replies already streaming by one chunk per token
//! rather than by the whole prompt, or by a part of a chunk where the model can stop inside
//! one (`Model::pause_prefill`).
//!
//! Every token is decoded through `decode_slots`, whether the request is alone or
//! not, so its output does not depend on what else is running: a greedy request is
//! byte-identical alone or beside three others. Token choice is the `Picker` the
//! single-sequence path uses. A greedy request that is alone in slot 0 is decoded with the
//! model's drafts where it can go back to plain steps at any token
//! (`Model::drafts_beside_slots`); its tokens are the same. Several requests are drafted for
//! together where the model verifies runs of several slots in one pass (`Model::verify_slots`),
//! the rows shared by what each draft is worth (`share`).
//!
//! When every slot is busy, the waiting request whose prompt the prefix cache can
//! restore furthest goes next; one that has waited `max_wait` goes first instead,
//! oldest first, so none starves.
//!
//! Three rules may be turned on ([`Rules`]). `fill`: a turn is a decode step and as much of the prompts, in
//! the order they came, as keeps it within a time, instead of a chunk's part of three steps' length.
//! `first`: a prompt that has just come and fits a chunk is read next, a short one even while another's
//! long chunk waits. `drafts`: a request verifies its drafts as long as the chance that all of them count is above half
//! of the busy requests' share of a step's rows. None of them changes what a request answers: chunks are cut into parts by the
//! model's layers, never into other rows.
//!
//! A request marked `background` yields to the others: none is admitted while a
//! foreground request waits, and with several slots the last free one is kept for
//! foreground work, so bulk requests never fill the model.

use crate::share::{Luck, Share};
pub use crate::share::Counts;
use crate::{FinishReason, Generation, LogitProcessor, Picker, SampleOpts};
use ojas_core::Model;
use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// A generation to run.
pub struct Request {
    pub prompt: Vec<u32>,
    pub max_tokens: usize,
    /// `None` or a temperature of 0 for greedy decoding.
    pub opts: Option<SampleOpts>,
    pub processor: Option<Box<dyn LogitProcessor>>,
    /// Ids that end the generation; emitted as its last token.
    pub stop: Vec<u32>,
    /// Ids never chosen.
    pub banned: Vec<u32>,
    /// Message boundaries in the prompt, for the prefix cache.
    pub marks: Vec<usize>,
    /// Token ranges the document cache may serve (`Model::set_prefix_docs`).
    pub docs: Vec<(usize, usize)>,
    /// Whether the prompt may be restored from the prefix cache.
    pub reuse: bool,
    /// The prompt's images, when it has any.
    pub images: Option<crate::image::PromptImages>,
    /// Bulk work that someone is not waiting on: admitted after every foreground
    /// request, and never into the last free slot of several.
    pub background: bool,
}

impl Request {
    /// The prompt as the prefix cache knows it: by key where it holds images.
    fn cache_ids(&self) -> &[u32] { self.images.as_ref().map_or(&self.prompt, |i| &i.keys) }
}

/// What happens to a request, reported as it happens.
#[derive(Debug)]
pub enum Event {
    /// Prompt tokens processed so far, of the total.
    Prefill(usize, usize),
    Token(u32),
    Done(Generation),
}

/// Receives each request's events; returning false ends that request.
pub type Sink<'s> = dyn FnMut(u64, Event) -> bool + 's;

struct Waiting {
    id: u64,
    req: Request,
    arrived: Instant,
}

enum Phase {
    /// Processing the prompt; this many of its tokens (all but the last) are done.
    Prompt(usize),
    Decode,
}

struct Running {
    id: u64,
    req: Request,
    picker: Picker,
    phase: Phase,
    /// The token to feed next, and the position to feed it at.
    cur: u32,
    pos: usize,
    out: Vec<u32>,
    cached_tokens: usize,
    prompt_cache: Option<ojas_core::PrefixRestore>,
    drafts: Drafts,
    /// Its place among the requests admitted, and whether a chunk of its prompt was begun.
    came: u64,
    begun: bool,
    /// How often its drafts were right against what their confidences said.
    luck: Luck,
}

/// How prompts and drafts share the steps of several requests.
#[derive(Clone, Copy, Debug, Default)]
pub struct Rules {
    /// The time that a turn with prompt rows in it may take, a decode step included.
    pub fill: Option<Duration>,
    pub drafts: bool,
    /// The time as for `fill`, of a turn with a part of a short prompt read beside a chunk that waits.
    pub first: Option<Duration>,
}

impl Rules {
    /// `OJAS_SCHED_FILL=1`, `OJAS_SCHED_DRAFTS=1`, `OJAS_SCHED_FIRST=1`; `OJAS_SCHED_MS`, 100 unless set.
    pub fn from_env() -> Rules {
        let on = |name: &str| std::env::var(name).is_ok_and(|v| v == "1");
        let time = Duration::from_millis(std::env::var("OJAS_SCHED_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(100));
        Rules { fill: on("OJAS_SCHED_FILL").then_some(time), drafts: on("OJAS_SCHED_DRAFTS"), first: on("OJAS_SCHED_FIRST").then_some(time) }
    }
}

/// The shortest part of a prompt worth beginning in what is left of a turn.
const PART: Duration = Duration::from_millis(5);

/// Rows that a drafted step writes at most.
const DRAFTED_ROWS: usize = 32;

/// Whether drafted steps of a request pay: their count, the tokens they gave, and the plain
/// steps since the last of them.
#[derive(Default)]
struct Drafts { steps: u32, tokens: f64, since: u32, tries: u32 }

impl Drafts {
    /// Steps imagined beside the first few, which say little about the text.
    const PRIOR: f64 = 8.0;
    /// Plain steps after which drafts that did not pay are tried again: few at first, since an answer
    /// often begins with what cannot be guessed, then twice as many each time, up to 64.
    fn wait(&self) -> u32 { 8 << self.tries.min(3) }

    /// `cost`: what a drafted step takes at most, in plain steps.
    fn pay(&self, cost: f64) -> bool {
        let steps = self.steps as f64;
        self.steps < 4 || self.since >= self.wait() || self.tokens + Self::PRIOR * 1.2 * cost > 1.05 * cost * (steps + Self::PRIOR)
    }

    fn note(&mut self, tokens: usize) {
        // the record fades, so that a change of text shows
        if self.steps >= 64 { self.steps /= 2; self.tokens /= 2.0; }
        self.steps += 1;
        self.tokens += tokens as f64;
        // a try after a pause: one that lands starts the count again
        if self.since > 1 { self.tries = if tokens > 2 { 0 } else { self.tries + 1 }; }
        self.since = 0;
    }
}

/// Prompt tokens the draft model has yet to read from which the first token goes out before it does.
const LONG_PROMPT: usize = 256;

impl Running {
    /// Whether the next token is chosen on the host from logits rather than taken
    /// as the device's argmax.
    fn picks_on_host(&self) -> bool {
        self.picker.sampled() || !self.req.banned.is_empty() || self.req.processor.is_some()
    }

    /// Whether any token may come next: a draft model's guesses then have a fair chance.
    fn picks_freely(&self) -> bool { self.req.banned.is_empty() && self.req.processor.is_none() }
}

/// `slots` in as few passes of up to `most` as take them, of about the same size.
fn even(slots: &[usize], most: usize) -> std::slice::Chunks<'_, usize> {
    slots.chunks(slots.len().div_ceil(slots.len().div_ceil(most.max(1)).max(1)).max(1))
}

pub struct Batch<'m, M: Model + ?Sized> {
    model: &'m M,
    slots: Vec<Option<Running>>,
    waiting: VecDeque<Waiting>,
    max_wait: Duration,
    /// The slot whose prompt the next prefill step serves, rotated so two long
    /// prompts progress together.
    prompt_turn: usize,
    /// The slots whose chunks wait inside the model, and where each one's ends.
    paused: Vec<(usize, usize)>,
    /// The same of a short prompt read beside it (`Model::prefill_aside`).
    aside: Option<(usize, usize)>,
    rules: Rules,
    came: u64,
    /// What the last decode steps without drafts took, and the last with drafts.
    took: [VecDeque<Duration>; 2],
    /// When a turn with prompt rows in it is to end.
    ends: Option<Instant>,
    share: Share,
    counts: Counts,
    /// When the last step ended, if it left requests.
    left: Option<Instant>,
}

impl<'m, M: Model + ?Sized> Batch<'m, M> {
    pub fn new(model: &'m M, max_wait: Duration) -> Self {
        Batch {
            model, slots: (0..model.max_slots()).map(|_| None).collect(), waiting: VecDeque::new(), max_wait,
            prompt_turn: 0, paused: Vec::new(), aside: None, rules: Rules::from_env(), came: 0, took: Default::default(), ends: None, share: Share::default(), counts: Counts::default(), left: None,
        }
    }

    /// Go by these rules, not by those of the environment.
    pub fn with_rules(self, rules: Rules) -> Self { Batch { rules, ..self } }

    pub fn submit(&mut self, id: u64, req: Request) {
        self.waiting.push_back(Waiting { id, req, arrived: Instant::now() });
    }

    /// Whether nothing is running or waiting.
    pub fn is_idle(&self) -> bool { self.waiting.is_empty() && self.slots.iter().all(Option::is_none) }

    /// A slot no request holds, for work outside the batch between steps.
    pub fn free_slot(&self) -> Option<usize> { self.slots.iter().position(Option::is_none) }

    /// Requests running and waiting.
    pub fn load(&self) -> (usize, usize) { (self.slots.iter().flatten().count(), self.waiting.len()) }

    /// What the steps so far did and where their time went.
    pub fn counts(&self) -> Counts { self.counts }

    /// The same, and count from zero again.
    pub fn take_counts(&mut self) -> Counts { std::mem::take(&mut self.counts) }

    /// Admit, process one prompt chunk, and decode one token for every generating
    /// slot.
    pub fn step(&mut self, sink: &mut Sink<'_>) {
        // a turn is what passes between the ends of two decode steps
        let turn = self.left.take();
        if let Some(t) = turn { self.counts.between += t.elapsed(); }
        self.admit(sink);
        let t0 = Instant::now();
        let mut read = false;
        let ready = self.slots.iter().flatten().any(|r| matches!(r.phase, Phase::Decode));
        if self.slots.iter().flatten().any(|r| matches!(r.phase, Phase::Prompt(_))) {
            self.prompt_turn(ready, turn.unwrap_or(t0), sink);
            read = ready;
            self.counts.prompt += t0.elapsed();
            if ready { self.counts.held += t0.elapsed(); }
        }
        let (t0, drafted) = (Instant::now(), self.counts.drafted);
        self.decode_step(sink);
        self.ends = None;
        if ready {
            let took = &mut self.took[usize::from(self.counts.drafted > drafted)];
            took.push_back(t0.elapsed());
            if took.len() > 8 { took.pop_front(); }
        }
        if let Some(t) = turn.filter(|_| read) { self.counts.turn(t.elapsed()); }
        self.left = (!self.is_idle()).then(Instant::now);
    }

    fn admit(&mut self, sink: &mut Sink<'_>) {
        while let Some(slot) = self.slots.iter().position(Option::is_none) {
            let Some(i) = self.next_waiting() else { return };
            let free = self.slots.iter().filter(|s| s.is_none()).count();
            if self.waiting[i].req.background && self.slots.len() > 1 && free == 1 { return; }
            // a request that would run out of memory in the middle of its answer waits for others to end
            let (w, capacity) = (&self.waiting[i], self.model.context_capacity());
            let rows = w.req.prompt.len().saturating_add(w.req.max_tokens).min(capacity);
            let fits = w.req.prompt.len() > capacity || self.model.hold_slot(slot, rows);
            if !fits && self.slots.iter().any(Option::is_some) { return; }
            let w = self.waiting.remove(i).unwrap();
            if !fits {
                self.counts.admitted += 1;
                sink(w.id, Event::Done(Generation { tokens: Vec::new(), finish: FinishReason::Refused, cached_tokens: 0, prompt_cache: None }));
                continue;
            }
            self.start(slot, w, sink);
            if self.slots[slot].is_none() { self.model.release_slot(slot); }
        }
    }

    /// The waiting request to admit next, foreground requests before background
    /// ones: within a class the oldest one past `max_wait`, else the one the prefix
    /// cache can restore furthest, earliest first among equals.
    fn next_waiting(&self) -> Option<usize> {
        let now = Instant::now();
        let background = self.waiting.iter().all(|w| w.req.background);
        let class = |w: &Waiting| w.req.background == background;
        if let Some(i) = self.waiting.iter().position(|w| class(w) && now - w.arrived >= self.max_wait) { return Some(i); }
        let cached = |w: &Waiting| {
            let ids = w.req.cache_ids();
            self.model.cached_prefix_len(&ids[..ids.len().min(w.req.prompt.len()).saturating_sub(1)])
        };
        (0..self.waiting.len()).rev().filter(|&i| class(&self.waiting[i])).max_by_key(|&i| cached(&self.waiting[i]))
    }

    fn start(&mut self, slot: usize, w: Waiting, sink: &mut Sink<'_>) {
        let Waiting { id, mut req, arrived } = w;
        self.counts.admitted += 1;
        self.counts.queued += arrived.elapsed();
        let capacity = self.model.context_capacity();
        if req.prompt.is_empty() || req.max_tokens == 0 || req.prompt.len() > capacity {
            let finish = if req.prompt.len() > capacity { FinishReason::Refused } else { FinishReason::Length };
            sink(id, Event::Done(Generation { tokens: Vec::new(), finish, cached_tokens: 0, prompt_cache: None }));
            return;
        }
        req.max_tokens = req.max_tokens.min(capacity.saturating_sub(req.prompt.len()).saturating_add(1));
        let pre = &req.prompt[..req.prompt.len() - 1];
        let model = self.model;
        let (mut start, mut prompt_cache) = (0, None);
        let addressed = model.with_slot(slot, &mut || {
            model.set_prefix_reuse(req.reuse);
            if !req.reuse { model.reset_session(); }
            model.set_prefix_marks(&req.marks);
            model.set_prefix_docs(&req.docs, req.reuse);
            start = crate::image::reuse_start(model, req.images.as_ref(), pre);
            prompt_cache = model.prefix_cache_stats().map(|s| s.last);
            if pre.is_empty() { model.prefill(&[], 0); }
        });
        let total = pre.len();
        let running = Running {
            id, picker: Picker::new(&req.prompt, req.opts.as_ref()),
            phase: if start < total { Phase::Prompt(start) } else { Phase::Decode },
            cur: *req.prompt.last().unwrap(), pos: total, out: Vec::new(),
            cached_tokens: prompt_cache.map_or(start, |r| r.reused_tokens), prompt_cache, drafts: Drafts::default(), came: self.came, begun: false, luck: Luck::default(), req,
        };
        self.came += 1;
        self.slots[slot] = Some(running);
        if !addressed {
            self.finish(slot, FinishReason::Refused, sink);
        } else if !sink(id, Event::Prefill(start, total)) {
            self.finish(slot, FinishReason::Caller, sink);
        }
    }

    /// Prompts' part of the turn that began at `turn`, while others may be `decoding`.
    fn prompt_turn(&mut self, decoding: bool, turn: Instant, sink: &mut Sink<'_>) {
        let model = self.model;
        let step = self.next_step();
        let until = |time: Duration| (turn + time.saturating_sub(step)).saturating_duration_since(Instant::now());
        if let Some(time) = self.rules.first.filter(|_| decoding) {
            if self.aside_step(until(time).max(PART), sink) {
                self.ends = Some(turn + time);
                return;
            }
        }
        let Some(time) = self.rules.fill.filter(|_| decoding) else { return self.prompt_step(sink) };
        let timed = model.prefill_within(until(time).max(PART), true);
        let prompts = |b: &Self| b.slots.iter().flatten().filter(|r| matches!(r.phase, Phase::Prompt(_))).count();
        let all = prompts(self);
        loop {
            self.prompt_step(sink);
            // a prompt that is done has its first token next
            let left = until(time);
            if !timed || left < PART || prompts(self) < all || model.prefill_paused() { break; }
            model.prefill_within(left, false);
        }
        model.prefill_within(Duration::ZERO, true);
        self.ends = Some(turn + time);
    }

    /// How long the decode step to come may take: as long as the middle one of the last of its kind, or what
    /// the record of steps says where there was none. A step begun late has fewer drafts (`Self::ends`).
    fn next_step(&self) -> Duration {
        let users = self.slots.iter().flatten().filter(|r| matches!(r.phase, Phase::Decode)).count();
        let room = self.model.verify_rows_for(users);
        let each = users.min(room).max(1);
        let drafted = room >= 2 && !crate::spec_disabled() && (users < room || users > self.model.decode_slots_most()) && self.share.pays_in(users, each);
        let mut known: Vec<Duration> = self.took[usize::from(drafted)].iter().copied().collect();
        known.sort();
        known.get(known.len() / 2).copied().unwrap_or_else(|| self.share.expects(users, if drafted { room } else { each }, drafted))
    }

    /// Read on, or begin to, a short prompt beside a chunk that waits; false when there is none.
    fn aside_step(&mut self, time: Duration, sink: &mut Sink<'_>) -> bool {
        let model = self.model;
        if self.aside.is_none() && self.paused.is_empty() { return false; }
        let new = match self.aside {
            Some(_) => None,
            None => {
                let rows = model.prefill_aside_rows();
                // a chunk no longer than that is done soon, and then the short ones are read together
                let waits: usize = self.paused.iter().map(|&(s, end)| match self.slots[s].as_ref().map(|r| &r.phase) { Some(&Phase::Prompt(done)) => end - done, _ => 0 }).sum();
                if waits <= rows { return false; }
                let new = (0..self.slots.len()).filter(|&s| self.slots[s].as_ref().is_some_and(|r| !r.begun && r.req.images.is_none()
                    && matches!(r.phase, Phase::Prompt(done) if r.req.prompt.len() - 1 - done <= rows))).min_by_key(|&s| self.slots[s].as_ref().unwrap().came);
                let Some(slot) = new else { return false };
                Some(slot)
            }
        };
        if !model.prefill_aside(true) { return false; }
        model.prefill_within(time, true);
        model.pause_prefill(true);
        let mut taken = true;
        let (slot, end) = match (new, self.aside) {
            (Some(slot), _) => {
                let r = self.slots[slot].as_mut().unwrap();
                r.begun = true;
                let Phase::Prompt(done) = r.phase else { unreachable!() };
                let end = r.req.prompt.len() - 1;
                taken = model.grow_slot(slot, end);
                let chunk = &r.req.prompt[done..end];
                if taken { model.with_slot(slot, &mut || taken = crate::image::prefill_chunk(model, None, chunk, done)); }
                (slot, end)
            }
            (None, at) => { model.resume_prefill(); at.unwrap() }
        };
        model.pause_prefill(false);
        let waits = taken && model.prefill_paused();
        model.prefill_within(Duration::ZERO, true);
        model.prefill_aside(false);
        self.aside = waits.then_some((slot, end));
        if !waits { self.chunk_done(slot, end, taken, sink); }
        true
    }

    /// Process the next chunk of one prompt still in progress.
    fn prompt_step(&mut self, sink: &mut Sink<'_>) {
        let n = self.slots.len();
        let model = self.model;
        let decoding = self.slots.iter().flatten().any(|r| matches!(r.phase, Phase::Decode));
        // with nothing to decode it need not wait any longer
        if let Some((slot, end)) = self.aside.filter(|_| !decoding) {
            model.prefill_aside(true);
            model.resume_prefill();
            model.prefill_aside(false);
            self.aside = None;
            self.chunk_done(slot, end, true, sink);
            return;
        }
        if !self.paused.is_empty() {
            model.pause_prefill(decoding);
            model.resume_prefill();
            model.pause_prefill(false);
            if !model.prefill_paused() { for (slot, end) in std::mem::take(&mut self.paused) { self.chunk_done(slot, end, true, sink); } }
            return;
        }
        // rows done and left of the prompt in a slot
        let left = |s: usize| match self.slots[s].as_ref() {
            Some(r) => match r.phase { Phase::Prompt(done) if self.aside.is_none_or(|a| a.0 != s) => Some((done, r.req.prompt.len() - 1 - done)), _ => None },
            None => None,
        };
        let Some(mut slot) = (0..n).map(|k| (self.prompt_turn + k) % n).find(|&s| left(s).is_some()) else { return };
        let step = if decoding { model.prefill_between() } else { model.prefill_step() }.max(1);
        // a long prompt begins after the one that has begun: by turns both would end when the last does
        if let Some((0, rows)) = left(slot).filter(|l| l.1 > step) {
            if let Some(begun) = (0..n).filter(|&s| left(s).is_some_and(|l| l.0 > 0 && l.1 <= rows)).min_by_key(|&s| left(s)) { slot = begun; }
        }
        // by the rules the first to come goes first, before it a new one that one chunk brings to its first token;
        // a longer one would only hold up those before it
        let came = |s: &usize| self.slots[*s].as_ref().map(|r| r.came);
        let mut order: Vec<usize> = (0..n).map(|k| (slot + k) % n).collect();
        if self.rules.fill.is_some() { order.sort_by_key(came); }
        if self.rules.first.is_some() { order.sort_by_key(|&s| (self.slots[s].as_ref().is_none_or(|r| r.begun) || left(s).is_none_or(|l| l.1 > step), self.rules.fill.and(came(&s)))); }
        if let Some(&s) = order.iter().find(|&&s| left(s).is_some()) { slot = s; }
        self.prompt_turn = (slot + 1) % n;
        let next = |s: usize| {
            let r = self.slots[s].as_ref()?;
            let Phase::Prompt(done) = r.phase else { return None };
            if self.aside.is_some_and(|a| a.0 == s) { return None; }
            Some((s, done, (done + step).min(r.req.prompt.len() - 1)))
        };
        let mut chunks = vec![next(slot).unwrap()];
        // the prompts after it come along where the model reads them together as it does alone
        let plain = |s: usize| self.slots[s].as_ref().is_some_and(|r| r.req.images.is_none());
        if plain(slot) {
            let mut rows = vec![chunks[0].2 - chunks[0].1];
            for c in order.iter().filter(|&&s| s != slot).filter_map(|&s| next(s)).filter(|c| plain(c.0)) {
                rows.push(c.2 - c.1);
                if model.prefill_shares(&rows) { chunks.push(c); } else { rows.pop(); }
            }
        }
        // another program may have taken what was kept: that ends one request, not all
        let lost: Vec<usize> = chunks.iter().filter(|c| !model.grow_slot(c.0, c.2)).map(|c| c.0).collect();
        chunks.retain(|c| !lost.contains(&c.0));
        for slot in lost { self.finish(slot, FinishReason::Refused, sink); }
        if chunks.is_empty() { return; }
        for c in &chunks { self.slots[c.0].as_mut().unwrap().begun = true; }
        let mut taken = true;
        model.pause_prefill(decoding);
        if let [(slot, done, end)] = chunks[..] {
            let r = self.slots[slot].as_ref().unwrap();
            let chunk = &r.req.prompt[done..end];
            model.with_slot(slot, &mut || taken = crate::image::prefill_chunk(model, r.req.images.as_ref(), chunk, done));
        } else {
            let jobs: Vec<(usize, &[u32], usize)> = chunks.iter().map(|&(s, done, end)| (s, &self.slots[s].as_ref().unwrap().req.prompt[done..end], done)).collect();
            taken = model.prefill_slots(&jobs);
        }
        model.pause_prefill(false);
        let ends: Vec<(usize, usize)> = chunks.iter().map(|c| (c.0, c.2)).collect();
        if taken && model.prefill_paused() { self.paused = ends; } else { for (slot, end) in ends { self.chunk_done(slot, end, taken, sink); } }
    }

    /// Slot `slot`'s prompt is processed up to `end`, unless the model did not take the chunk.
    fn chunk_done(&mut self, slot: usize, end: usize, taken: bool, sink: &mut Sink<'_>) {
        let r = self.slots[slot].as_mut().unwrap();
        let total = r.req.prompt.len() - 1;
        r.phase = if end == total { Phase::Decode } else { Phase::Prompt(end) };
        let id = r.id;
        if ojas_core::device_fault::is_faulted() {
            self.finish(slot, FinishReason::Fault, sink);
        } else if !taken {
            self.finish(slot, FinishReason::Refused, sink);
        } else if !sink(id, Event::Prefill(end, total)) {
            self.finish(slot, FinishReason::Caller, sink);
        }
    }

    /// Decode one token for every slot past its prompt, in one pass.
    fn decode_step(&mut self, sink: &mut Sink<'_>) {
        let mut slots: Vec<usize> = (0..self.slots.len())
            .filter(|&s| matches!(self.slots[s].as_ref().map(|r| &r.phase), Some(Phase::Decode)))
            .collect();
        slots.retain(|&s| {
            let fits = self.model.grow_slot(s, self.slots[s].as_ref().unwrap().pos + DRAFTED_ROWS);
            if !fits { self.finish(s, FinishReason::Refused, sink); }
            fits
        });
        if slots.is_empty() { return; }
        if self.drafted_step(sink) || self.shared_drafts(&slots, sink) { return; }
        for part in even(&slots, self.model.decode_slots_most()) { self.plain_step(part, sink); }
    }

    /// Decode one token for each of `slots`, which one pass takes.
    fn plain_step(&mut self, slots: &[usize], sink: &mut Sink<'_>) {
        let steps: Vec<(usize, u32, usize)> = slots.iter()
            .map(|&s| self.slots[s].as_ref().map(|r| (s, r.cur, r.pos)).unwrap())
            .collect();
        let t0 = Instant::now();
        let ids = self.model.decode_slots(&steps);
        self.share.stepped(steps.len(), t0.elapsed());
        self.count(steps.len(), steps.len(), t0.elapsed());
        let faulted = ojas_core::device_fault::is_faulted();
        for (i, &slot) in slots.iter().enumerate() {
            let outcome = match (&ids, faulted) {
                (_, true) => Err(FinishReason::Fault),
                (None, _) => Err(FinishReason::Refused),
                (Some(ids), _) => self.choose(slot, i, 0, ids[i]),
            };
            match outcome {
                Ok(t) => self.emit(slot, t, sink),
                Err(finish) => self.finish(slot, finish, sink),
            }
        }
    }

    /// Decode with drafts if the one request there is may: the tokens of one drafted step.
    fn drafted_step(&mut self, sink: &mut Sink<'_>) -> bool {
        let model = self.model;
        if !model.drafts_beside_slots() || self.slots.iter().skip(1).any(Option::is_some) { return false; }
        let Some(r) = self.slots[0].as_mut() else { return false };
        let (left, room) = (r.req.max_tokens - r.out.len(), model.context_capacity().saturating_sub(r.pos));
        if r.picks_on_host() || r.picker.sampled() || crate::spec_disabled() || left < 2 || !model.has_mtp() || model.mtp_verify_width() > room { return false; }
        let first = r.out.is_empty() && model.mtp_catch_up(r.pos) >= LONG_PROMPT;
        if first || !model.mtp_step_cost().is_some_and(|c| r.drafts.pay(c)) {
            r.drafts.since += 1;
            return false;
        }
        let t0 = Instant::now();
        let Some(tokens) = model.mtp_step_committed(r.cur, r.pos) else { return false };
        // its rows are the model's affair: the kept ones stand for them
        self.counts.drafted += 1;
        self.count(tokens.len(), tokens.len(), t0.elapsed());
        let r = self.slots[0].as_mut().unwrap();
        if ojas_core::device_fault::is_faulted() {
            self.finish(0, FinishReason::Fault, sink);
            return true;
        }
        r.drafts.note(tokens.len());
        for t in tokens {
            self.emit(0, t, sink);
            if self.slots[0].is_none() { break; }
        }
        true
    }

    fn count(&mut self, rows: usize, tokens: usize, took: Duration) {
        let c = &mut self.counts;
        c.steps += 1;
        c.rows += rows as u64;
        c.tokens += tokens as u64;
        c.step += took;
    }

    /// Decode every slot of `slots` with drafts for those whose tokens are the device's argmax,
    /// all in one pass, or in two where the slots alone fill one.
    fn shared_drafts(&mut self, slots: &[usize], sink: &mut Sink<'_>) -> bool {
        let model = self.model;
        let room = model.verify_rows_for(slots.len());
        // a step that all of them fill has no rows for drafts
        if slots.len() >= room && slots.len() <= model.decode_slots_most() { return false; }
        // a request alone in slot 0 has had its choice, unless its tokens are sampled
        let alone = slots == [0] && self.slots.iter().flatten().count() == 1 && model.drafts_beside_slots() && !self.slots[0].as_ref().unwrap().picker.sampled();
        if room < 2 || alone || crate::spec_disabled() { return false; }
        let parts: Vec<&[usize]> = even(slots, room).collect();
        let (each, sampled) = (parts[0].len(), model.runs_have_logits());
        let block = Share::block(each, room);
        let seqs: Vec<(usize, u32, usize)> = slots.iter().filter_map(|&s| {
            let r = self.slots[s].as_ref().unwrap();
            let left = (r.req.max_tokens - r.out.len()).min(model.context_capacity().saturating_sub(r.pos));
            ((!r.picks_on_host() || sampled && r.picks_freely()) && left >= block).then_some((s, r.cur, r.pos))
        }).collect();
        if seqs.is_empty() { return false; }
        if !self.share.pays_in(seqs.len(), seqs.len().min(each)) {
            self.share.plain();
            return false;
        }
        // what is left of a turn's time may have room for fewer rows, or for no drafts
        let left = |ends: Option<Instant>| ends.map(|e| e.saturating_duration_since(Instant::now()));
        if left(self.ends).is_some_and(|t| self.share.expects(seqs.len(), each + 1, true) > t) { return false; }
        let t0 = Instant::now();
        let Some(made) = model.draft_slots(&seqs, block - 1) else { return false };
        let draft = t0.elapsed();
        self.counts.draft += draft;
        self.counts.drafted += 1;
        let (mut kept, mut took) = (0, Duration::ZERO);
        for part in parts {
            let drafts: Vec<&[(u32, f32)]> = part.iter().map(|s| seqs.iter().position(|q| q.0 == *s).map_or(&[][..], |i| &made[i][..])).collect();
            let sure: Vec<Vec<f32>> = drafts.iter().map(|d| d.iter().map(|t| t.1).collect()).collect();
            let room = left(self.ends).map_or(room, |t| self.share.rows_in(t, part.len(), room));
            let take = if self.rules.drafts {
                let luck: Vec<&Luck> = part.iter().map(|&s| &self.slots[s].as_ref().unwrap().luck).collect();
                self.share.above(&sure, &luck, room)
            } else { self.share.choose(&sure, room) };
            let runs: Vec<(usize, Vec<u32>, usize)> = part.iter().zip(&drafts).zip(&take).map(|((&s, d), &n)| {
                let r = self.slots[s].as_ref().unwrap();
                (s, std::iter::once(r.cur).chain(d[..n].iter().map(|t| t.0)).collect(), r.pos)
            }).collect();
            let rows: usize = runs.iter().map(|r| r.1.len()).sum();
            let t0 = Instant::now();
            let got = model.verify_slots(&runs.iter().map(|r| (r.0, &r.1[..], r.2)).collect::<Vec<_>>());
            let step = t0.elapsed();
            let faulted = ojas_core::device_fault::is_faulted();
            let mut taken = 0;
            for (i, (slot, fed, _)) in runs.iter().enumerate() {
                let Some(ids) = got.as_ref().filter(|_| !faulted) else {
                    self.finish(*slot, if faulted { FinishReason::Fault } else { FinishReason::Refused }, sink);
                    continue;
                };
                // each row's token is chosen as in a step of its own, as long as the row was fed the one before
                let (mut right, mut going) = (0, true);
                for (j, &t) in ids[i].iter().enumerate() {
                    match self.choose(*slot, i, j, t) {
                        Ok(t) => {
                            going = fed.get(j + 1) == Some(&t);
                            right += going as usize;
                            taken += 1;
                            self.emit(*slot, t, sink);
                        }
                        Err(finish) => self.finish(*slot, finish, sink),
                    }
                    if !going || self.slots[*slot].is_none() { break; }
                }
                if let Some(r) = self.slots[*slot].as_mut() { r.luck.note(&self.share, &sure[i][..fed.len() - 1], right); }
                self.share.verified(&sure[i][..fed.len() - 1], right);
                self.counts.drafts += fed.len() as u64 - 1;
                self.counts.right += right as u64;
            }
            self.share.stepped(rows, step);
            self.count(rows, taken, step);
            kept += taken;
            took += step;
        }
        self.share.drafted(seqs.len(), draft, took, kept);
        true
    }

    /// Slot `slot`'s next token: row `j` of entry `i` of the last decode step, `argmax` its
    /// device argmax.
    fn choose(&mut self, slot: usize, i: usize, j: usize, argmax: u32) -> Result<u32, FinishReason> {
        let r = self.slots[slot].as_mut().unwrap();
        if !r.picks_on_host() { return Ok(argmax); }
        if r.picks_freely() {
            if let Some(t) = self.model.run_top(i, j).and_then(|top| r.picker.pick_top(top)) { return Ok(t); }
        }
        let mut logits = if j == 0 { self.model.slot_logits(i) } else { self.model.run_logits(i, j) }.ok_or(FinishReason::NoLogits)?;
        r.picker.pick(&mut logits, &r.req.banned, r.req.processor.as_deref_mut()).ok_or(FinishReason::NoAllowedToken)
    }

    /// Append a decoded token and end the request if it is done, checking in the
    /// single-sequence path's order: a stop id, the caller, a finished processor,
    /// then the length limit.
    fn emit(&mut self, slot: usize, t: u32, sink: &mut Sink<'_>) {
        let r = self.slots[slot].as_mut().unwrap();
        r.out.push(t);
        r.cur = t;
        r.pos += 1;
        let finish = if r.req.stop.contains(&t) {
            Some(FinishReason::Stop)
        } else if !sink(r.id, Event::Token(t)) {
            Some(FinishReason::Caller)
        } else if r.req.processor.as_ref().is_some_and(|p| p.finished()) {
            Some(FinishReason::Complete)
        } else {
            r.picker.note(t);
            (r.out.len() >= r.req.max_tokens).then_some(FinishReason::Length)
        };
        if let Some(finish) = finish { self.finish(slot, finish, sink); }
    }

    fn finish(&mut self, slot: usize, finish: FinishReason, sink: &mut Sink<'_>) {
        let r = self.slots[slot].take().unwrap();
        self.model.release_slot(slot);
        sink(r.id, Event::Done(Generation {
            tokens: r.out, finish, cached_tokens: r.cached_tokens, prompt_cache: r.prompt_cache,
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::collections::HashMap;

    const VOCAB: usize = 64;
    const STOP: u32 = 0;

    /// A slotted model whose next token depends only on the slot's own history: the
    /// sum of every token fed to the slot, so a slot that saw another slot's tokens
    /// or skipped one answers differently.
    struct Mock {
        slots: usize,
        /// Its own prefill step.
        step: usize,
        cur: Cell<usize>,
        state: RefCell<Vec<u64>>,
        cached: HashMap<usize, usize>,
        calls: RefCell<Vec<String>>,
        /// Each entry's argmax in the last decode step.
        last: RefCell<Vec<u32>>,
        /// Tokens a drafted step commits; 0 = no drafts.
        drafts: usize,
        /// Rows of a step that verifies runs of several slots; 0 = none.
        verify: usize,
        /// Whether its rows all have logits, each row's argmax, and the states a slot's last run
        /// left after every row: which counts is known by where the slot goes on.
        sampled: bool,
        every: RefCell<Vec<Vec<u32>>>,
        open: RefCell<HashMap<usize, (usize, Vec<u64>)>>,
        /// Sequences a plain step takes.
        most: usize,
        /// Rows of a pass that several prompts share; 0 = none.
        share: usize,
        /// Calls a chunk takes where it may pause; 0 = chunks do not pause.
        parts: usize,
        pause: Cell<bool>,
        left: Cell<usize>,
        /// Rows of its second pass, whether that is on, what waits in the other, and milliseconds of a part; 0 = not timed.
        aside: usize,
        beside: Cell<bool>,
        other: Cell<usize>,
        part: u64,
        within: Cell<Duration>,
    }

    impl Mock {
        fn new(slots: usize) -> Self {
            Mock { slots, step: 256, cur: Cell::new(0), state: RefCell::new(vec![0; slots]), cached: HashMap::new(),
                   calls: RefCell::new(Vec::new()), last: RefCell::new(Vec::new()), drafts: 0, verify: 0, share: 0,
                   sampled: false, every: Default::default(), open: Default::default(), most: usize::MAX,
                   parts: 0, pause: Cell::new(false), left: Cell::new(0), aside: 0, beside: Cell::new(false), other: Cell::new(0), part: 0, within: Default::default() }
        }
        fn next(state: u64) -> u32 { (state * 7 % 61) as u32 }
        fn settle(&self, s: usize, pos: usize) {
            if let Some((base, after)) = self.open.borrow_mut().remove(&s) { self.state.borrow_mut()[s] = after[pos - base - 1]; }
        }
        fn logits(top: u32) -> Vec<f32> { (0..VOCAB as u32).map(|t| if t == top { 2.0 } else { (t % 7) as f32 * 0.2 }).collect() }
    }

    impl Model for Mock {
        fn n_layers(&self) -> usize { 1 }
        fn hidden_dim(&self) -> usize { 1 }
        fn context_capacity(&self) -> usize { 4096 }
        fn prefill_step(&self) -> usize { self.step }
        fn prefill(&self, tokens: &[u32], base: usize) {
            let s = self.cur.get();
            self.open.borrow_mut().remove(&s);
            if base == 0 { self.state.borrow_mut()[s] = 0; }
            self.state.borrow_mut()[s] += tokens.iter().map(|&t| t as u64).sum::<u64>();
            self.calls.borrow_mut().push(format!("prefill {s} {base}+{}", tokens.len()));
            assert_eq!(self.left.get(), 0, "a chunk begins while another waits");
            if self.pause.get() { self.left.set(self.parts); }
        }
        fn prefill_between(&self) -> usize { if self.parts > 0 { self.step } else { self.step.min(256) } }
        fn pause_prefill(&self, on: bool) { self.pause.set(on); }
        fn prefill_paused(&self) -> bool { self.left.get() > 0 }
        fn prefill_within(&self, time: Duration, _: bool) -> bool { self.within.set(time); self.part > 0 }
        fn prefill_aside_rows(&self) -> usize { self.aside }
        fn prefill_aside(&self, on: bool) -> bool {
            assert_ne!(self.beside.replace(on), on);
            self.left.swap(&self.other);
            self.calls.borrow_mut().push(if on { "aside" } else { "back" }.into());
            true
        }
        fn resume_prefill(&self) {
            self.calls.borrow_mut().push("resume".into());
            let parts = (self.within.get().as_millis() as usize).checked_div(self.part as usize).unwrap_or(1).max(1);
            std::thread::sleep(Duration::from_millis(self.part * parts as u64));
            self.left.set(if self.pause.get() { self.left.get().saturating_sub(parts) } else { 0 });
        }
        fn forward_id(&self, _: u32, _: usize) -> u32 { unreachable!("batched requests decode through slots") }
        fn max_slots(&self) -> usize { self.slots }
        fn with_slot(&self, s: usize, f: &mut dyn FnMut()) -> bool {
            self.cur.set(s);
            f();
            self.cur.set(0);
            true
        }
        fn reuse_prefix_len(&self, _: &[u32]) -> usize { 0 }
        fn cached_prefix_len(&self, tokens: &[u32]) -> usize { self.cached.get(&tokens.len()).copied().unwrap_or(0) }
        fn decode_slots(&self, steps: &[(usize, u32, usize)]) -> Option<Vec<u32>> {
            assert!(steps.len() <= self.most && !self.beside.get());
            for s in steps { self.settle(s.0, s.2); }
            self.calls.borrow_mut().push(format!("decode {}", steps.len()));
            let mut state = self.state.borrow_mut();
            let ids: Vec<u32> = steps.iter().map(|&(s, t, _)| {
                state[s] += t as u64;
                Self::next(state[s])
            }).collect();
            *self.last.borrow_mut() = ids.clone();
            Some(ids)
        }
        fn prefill_shares(&self, chunks: &[usize]) -> bool {
            let m: usize = chunks.iter().sum();
            m <= self.share && chunks.iter().all(|&c| c > 16 && (c <= 64) == (m <= 64))
        }
        fn prefill_slots(&self, jobs: &[(usize, &[u32], usize)]) -> bool {
            assert!(jobs.len() > 1 && self.prefill_shares(&jobs.iter().map(|j| j.1.len()).collect::<Vec<_>>()));
            for (s, tokens, base) in jobs {
                self.open.borrow_mut().remove(s);
                if *base == 0 { self.state.borrow_mut()[*s] = 0; }
                self.state.borrow_mut()[*s] += tokens.iter().map(|&t| t as u64).sum::<u64>();
            }
            self.calls.borrow_mut().push(format!("together {:?}", jobs.iter().map(|j| (j.0, j.2, j.1.len())).collect::<Vec<_>>()));
            assert_eq!(self.left.get(), 0, "a chunk begins while another waits");
            if self.pause.get() { self.left.set(self.parts); }
            true
        }
        fn verify_slots_rows(&self) -> usize { self.verify }
        fn draft_slots(&self, seqs: &[(usize, u32, usize)], most: usize) -> Option<Vec<Vec<(u32, f32)>>> {
            for s in seqs { self.settle(s.0, s.2); }
            self.calls.borrow_mut().push(format!("draft {}x{most}", seqs.len()));
            Some(seqs.iter().map(|&(s, cur, pos)| {
                let (mut state, mut t) = (self.state.borrow()[s], cur);
                (0..most).map(|j| {
                    state += t as u64;
                    t = Self::next(state);
                    // every fifth position is drafted wrong, and rather sure of it
                    if (pos + j) % 5 == 3 { t = (t + 1) % 61; }
                    (t, 0.96)
                }).collect()
            }).collect())
        }
        fn verify_slots(&self, runs: &[(usize, &[u32], usize)]) -> Option<Vec<Vec<u32>>> {
            let rows: usize = runs.iter().map(|r| r.1.len()).sum();
            assert!(rows <= self.verify);
            for r in runs { self.settle(r.0, r.2); }
            self.calls.borrow_mut().push(format!("verify {} of {rows}", runs.len()));
            let mut state = self.state.borrow_mut();
            let got: Vec<Vec<u32>> = runs.iter().map(|&(s, fed, pos)| {
                let after: Vec<u64> = fed.iter().scan(state[s], |sum, &t| { *sum += t as u64; Some(*sum) }).collect();
                state[s] = after[0];
                let next = after.iter().map(|&a| Self::next(a)).collect();
                self.open.borrow_mut().insert(s, (pos, after));
                next
            }).collect();
            *self.every.borrow_mut() = got.clone();
            *self.last.borrow_mut() = got.iter().map(|g| g[0]).collect();
            Some(got)
        }
        fn has_mtp(&self) -> bool { self.drafts > 0 }
        fn drafts_beside_slots(&self) -> bool { self.drafts > 0 }
        fn mtp_step_cost(&self) -> Option<f64> { Some(2.0) }
        fn mtp_step_committed(&self, cur: u32, _: usize) -> Option<Vec<u32>> {
            self.calls.borrow_mut().push("draft".into());
            let mut state = self.state.borrow_mut();
            let mut t = cur;
            Some((0..self.drafts).map(|_| { state[0] += t as u64; t = Self::next(state[0]); t }).collect())
        }
        /// Logits that depend on the entry's own state: a peak at its argmax over a
        /// spread wide enough for sampling to stray from it.
        fn slot_logits(&self, i: usize) -> Option<Vec<f32>> {
            Some(Self::logits(*self.last.borrow().get(i)?))
        }
        fn runs_have_logits(&self) -> bool { self.sampled }
        fn run_logits(&self, i: usize, j: usize) -> Option<Vec<f32>> { Some(Self::logits(*self.every.borrow().get(i)?.get(j)?)) }
        fn decode_slots_most(&self) -> usize { self.most }
    }

    fn request(prompt: Vec<u32>, max_tokens: usize) -> Request {
        Request { prompt, max_tokens, opts: None, processor: None, stop: vec![STOP], banned: Vec::new(),
                  marks: Vec::new(), docs: Vec::new(), reuse: true, images: None, background: false }
    }

    #[test]
    fn background_requests_wait_for_foreground_ones_and_leave_a_slot_free() {
        // One slot: the foreground request goes first although it arrived last.
        let model = Mock::new(1);
        let mut batch = Batch::new(&model, Duration::ZERO);
        batch.submit(0, Request { background: true, ..request(vec![5; 4], 1) });
        batch.submit(1, Request { background: true, ..request(vec![6; 4], 1) });
        batch.submit(2, request(vec![7; 4], 1));
        let mut order = Vec::new();
        while !batch.is_idle() {
            batch.step(&mut |id, e| {
                if matches!(e, Event::Prefill(..)) && !order.contains(&id) { order.push(id); }
                true
            });
        }
        assert_eq!(order, vec![2, 0, 1]);

        // Two slots: background work takes one and never the other.
        let model = Mock::new(2);
        let mut batch = Batch::new(&model, Duration::ZERO);
        batch.submit(0, Request { background: true, ..request(vec![5; 4], 50) });
        batch.submit(1, Request { background: true, ..request(vec![6; 4], 50) });
        batch.step(&mut |_, _| true);
        assert_eq!(batch.load(), (1, 1), "the second background request waits though a slot is free");
        batch.submit(2, request(vec![7; 4], 50));
        batch.step(&mut |_, _| true);
        assert_eq!(batch.load(), (2, 1), "a foreground request takes the slot kept for it");
    }

    #[test]
    fn the_load_counts_what_runs_and_what_waits() {
        let model = Mock::new(2);
        let mut batch = Batch::new(&model, Duration::from_secs(3600));
        for id in 0..2 { batch.submit(id, request(vec![5; 4], 1000)); }
        batch.step(&mut |_, _| true);
        assert_eq!(batch.load(), (2, 0));
        for id in 2..66 { batch.submit(id, Request { background: id % 2 == 0, ..request(vec![6; 4], 1) }); }
        batch.step(&mut |_, _| true);
        assert_eq!(batch.load(), (2, 64), "a full batch admits no one, bulk or not");
        assert_eq!(batch.free_slot(), None);
    }

    /// Run `reqs` to completion and return each one's generation by id.
    fn run(model: &dyn Model, reqs: Vec<Request>) -> HashMap<u64, Generation> {
        let mut batch = Batch::new(model, Duration::from_secs(3600));
        for (id, r) in reqs.into_iter().enumerate() { batch.submit(id as u64, r); }
        let mut done = HashMap::new();
        while !batch.is_idle() {
            batch.step(&mut |id, e| {
                if let Event::Done(g) = e { done.insert(id, g); }
                true
            });
        }
        done
    }

    fn prompts() -> Vec<Vec<u32>> {
        vec![(1..700).map(|i| i % 50 + 1).collect(), vec![3, 4, 5], (1..300).map(|i| i % 9 + 2).collect(), vec![8; 40]]
    }

    #[test]
    fn output_does_not_depend_on_what_else_is_running() {
        let alone: Vec<Vec<u32>> = prompts().into_iter()
            .map(|p| run(&Mock::new(4), vec![request(p, 30)]).remove(&0).unwrap().tokens)
            .collect();
        for slots in [1, 2, 4] {
            let together = run(&Mock::new(slots), prompts().into_iter().map(|p| request(p, 30)).collect());
            for (id, tokens) in alone.iter().enumerate() {
                assert_eq!(&together[&(id as u64)].tokens, tokens, "request {id} with {slots} slots");
            }
        }
    }

    /// A request alone is decoded with drafts, in plain steps while others are there, and with
    /// drafts again after: the same tokens, whatever length the drafted steps are cut to.
    #[test]
    fn a_lone_request_is_drafted_until_another_comes() {
        let run = |drafts: usize, second: bool, len: usize| {
            let model = Mock { drafts, ..Mock::new(3) };
            let mut batch = Batch::new(&model, Duration::ZERO);
            // no stop id: the lengths are what ends them
            batch.submit(0, Request { stop: Vec::new(), ..request(vec![5, 9, 4], len) });
            let (mut out, mut steps) = (vec![Vec::new(); 2], 0);
            while !batch.is_idle() {
                if steps == 3 && second { batch.submit(1, Request { stop: Vec::new(), ..request(vec![8, 3], 10) }); }
                batch.step(&mut |id, e| { if let Event::Done(g) = e { out[id as usize] = g.tokens; } true });
                steps += 1;
            }
            let calls = model.calls.borrow().iter().map(|c| if c == "draft" { 'd' } else if c == "decode 1" { '1' } else if c == "decode 2" { '2' } else { 'p' }).collect::<String>();
            (out, calls)
        };
        for len in [1, 2, 37, 40] {
            let (plain, calls) = run(0, true, len);
            assert!(!calls.contains('d') && plain[0].len() == len);
            let (alone, calls) = run(4, false, len);
            assert_eq!(alone[0], plain[0]);
            assert!(len < 2 || calls.contains('d') && !calls.contains('2'), "{calls}");
            let (joined, calls) = run(4, true, len);
            assert_eq!(joined, plain, "{calls}");
            assert!(len < 37 || calls.trim_matches('p').starts_with("ddd") && calls.contains("2222222222d"), "{calls}");
        }
        // drafts that bring one token a step for the price of two are given up, and tried again later
        let (_, calls) = run(1, false, 200);
        assert!(calls.matches('d').count() < 40 && calls.contains(&"1".repeat(60)), "{calls}");
    }

    /// Requests drafted for together get the tokens they get in plain steps, sampled ones and ones
    /// at their length limit among them.
    #[test]
    fn requests_drafted_for_together_answer_the_same() {
        let reqs = |n: usize| (0..n).map(|i| {
            let r = request(prompts()[i % 4].clone(), [30, 57, 9, 1, 40][i % 5]);
            if i == 2 { Request { opts: Some(SampleOpts { temperature: 0.8, seed: 4, ..Default::default() }), ..r } } else { r }
        }).collect::<Vec<_>>();
        for (slots, verify, most, sampled) in [(4, 16, 99, false), (8, 16, 99, false), (8, 8, 99, true), (6, 4, 99, false), (3, 8, 99, true), (4, 16, 99, true), (11, 8, 8, true), (11, 4, 4, true)] {
            let plain = run(&Mock::new(slots), reqs(11));
            let model = Mock { verify, most, sampled, ..Mock::new(slots) };
            let mut batch = Batch::new(&model, Duration::from_secs(3600));
            for (id, r) in reqs(11).into_iter().enumerate() { batch.submit(id as u64, r); }
            let (mut done, mut tokens) = (HashMap::new(), 0);
            while !batch.is_idle() {
                batch.step(&mut |id, e| { match e { Event::Done(g) => { done.insert(id, g); } Event::Token(_) => tokens += 1, _ => {} } true });
            }
            for id in 0..11 { assert_eq!(done[&id].tokens, plain[&id].tokens, "request {id}, {slots} slots, {verify} rows"); }
            let c = batch.counts();
            assert!(c.drafted > 0 && c.right > 0 && c.right < c.drafts && c.tokens >= tokens && c.rows >= c.tokens && c.admitted == 11, "{c}");
        }
    }

    #[test]
    fn drafts_that_miss_at_first_are_tried_again_soon_and_then_seldom() {
        let mut d = Drafts::default();
        let mut tried = Vec::new();
        for step in 0..300 {
            if d.pay(1.5) { d.note(1); tried.push(step); } else { d.since += 1; }
        }
        assert_eq!(tried, [0, 1, 2, 3, 12, 29, 62, 127, 192, 257]);
        // two that land after a pause bring them back
        let mut d = Drafts::default();
        for _ in 0..4 { d.note(1); }
        assert!(!d.pay(1.5));
        d.since = 8;
        assert!(d.pay(1.5));
        d.note(5);
        assert!(d.pay(1.5));
    }

    /// Prompts of a kind are read in one pass, as far as its rows go, and answered as when each is
    /// read alone; a pass waits inside the model like the chunk of one.
    #[test]
    fn prompts_of_a_kind_are_read_together() {
        let reqs = || [30usize, 700, 21, 27, 5, 300, 41, 20].iter().enumerate().map(|(i, &n)| request((0..n as u32).map(|t| t * 7 % 31 + i as u32 + 1).collect(), 12 + i)).collect::<Vec<_>>();
        let alone = run(&Mock::new(8), reqs());
        for parts in [0, 3] {
            let model = Mock { share: 512, step: 512, parts, ..Mock::new(8) };
            let got = run(&model, reqs());
            for id in 0..8 { assert_eq!(got[&id].tokens, alone[&id].tokens, "request {id}"); }
            let calls = model.calls.borrow();
            // 29, 20 of the short ones fill 64 rows with none to spare for the next, 26
            assert!(calls.iter().any(|c| c == "together [(0, 0, 29), (2, 0, 20)]"), "{calls:?}");
            assert!(calls.iter().any(|c| c == if parts > 0 { "together [(5, 0, 299), (1, 512, 187)]" } else { "together [(1, 0, 256), (5, 0, 256)]" }), "{calls:?}");
        }
    }

    #[test]
    fn long_prompts_are_processed_between_decode_steps() {
        let model = Mock::new(2);
        run(&model, vec![request(vec![1, 2], 20), request((0..1000).map(|i| i % 9 + 1).collect(), 2)]);
        let calls = model.calls.borrow();
        let first_chunk = calls.iter().position(|c| c.starts_with("prefill 1 0+256")).unwrap();
        let last_chunk = calls.iter().rposition(|c| c.starts_with("prefill 1 768+")).unwrap();
        let decodes_between = calls[first_chunk..last_chunk].iter().filter(|c| c.starts_with("decode")).count();
        assert_eq!(decodes_between, 3, "one decode step after each chunk: {calls:?}");
    }

    /// A chunk that waits inside the model is brought to its end with a decode step after each part,
    /// before another begins; prompts are cut as they are when nothing else runs.
    #[test]
    fn a_chunk_in_parts_lets_decode_steps_in_between() {
        let reqs = || vec![request(vec![1, 2], 20), request((0..1000).map(|i| i % 9 + 1).collect(), 5), request(vec![4; 700], 5)];
        let whole = run(&Mock::new(3), reqs());
        let model = Mock { step: 512, parts: 3, ..Mock::new(3) };
        let parted = run(&model, reqs());
        for id in 0..3 { assert_eq!(parted[&id].tokens, whole[&id].tokens, "request {id}"); }
        let calls = model.calls.borrow();
        assert!(calls.iter().any(|c| c == "prefill 1 0+512") && calls.iter().any(|c| c == "prefill 2 512+187"), "{calls:?}");
        for w in calls.windows(2) { assert!(w[0] != "resume" || w[1].starts_with("decode"), "{calls:?}"); }
        assert!(calls.iter().filter(|c| *c == "resume").count() >= 3);
    }

    /// By the rules prompts are read in the order they came, as many parts a turn as fit its time, and a short one
    /// that comes later beside the chunk that waits; every request answers as before.
    #[test]
    fn turns_are_filled_and_a_short_prompt_goes_beside_a_long_one() {
        let ms = Duration::from_millis;
        let reqs = || vec![request(vec![1, 2], 60), request((0..3000).map(|i| i % 9 + 1).collect(), 5), request(vec![4; 2000], 5), request(vec![3; 40], 9)].into_iter().map(|r| Request { stop: Vec::new(), ..r }).collect::<Vec<_>>();
        let whole = run(&Mock::new(4), reqs());
        for (fill, first, drafts) in [(true, false, false), (false, true, false), (false, false, true), (true, true, true)] {
            let model = Mock { step: 512, parts: 20, part: 3, aside: 64, verify: 16, ..Mock::new(4) };
            let rules = Rules { fill: fill.then_some(ms(30)), drafts, first: first.then_some(ms(30)) };
            let mut batch = Batch::new(&model, Duration::from_secs(3600)).with_rules(rules);
            let mut late = reqs();
            let last = late.pop().unwrap();
            for (id, r) in late.into_iter().enumerate() { batch.submit(id as u64, r); }
            let (mut done, mut turn, mut last) = (HashMap::new(), 0, Some(last));
            while !batch.is_idle() {
                turn += 1;
                if turn == 4 { batch.submit(3, last.take().unwrap()); model.calls.borrow_mut().push("comes".into()); }
                batch.step(&mut |id, e| { if let Event::Done(g) = e { done.insert(id, g); } true });
            }
            for id in 0..4 { assert_eq!(done[&id].tokens, whole[&id].tokens, "request {id}, {rules:?}"); }
            let calls = model.calls.borrow();
            let after = &calls[calls.iter().position(|c| c == "comes").unwrap() + 1..];
            if first { assert_eq!(after[..3], ["aside", "prefill 3 0+39", "back"], "{after:?}"); } else { assert!(!calls.iter().any(|c| c == "aside")); }
            // a chunk of twenty parts takes a few turns, not twenty, and the second long prompt comes after the first
            let (from, to) = (calls.iter().position(|c| c == "prefill 1 0+512").unwrap(), calls.iter().position(|c| c == "prefill 1 512+512").unwrap());
            assert_eq!(calls[from..to].iter().filter(|c| *c == "resume").count() <= 12, fill, "{calls:?}");
            let at = |c: &str| calls.iter().position(|d| d == c).unwrap();
            if fill { assert!(first || at("prefill 1 2560+439") < at("prefill 2 0+512"), "{calls:?}"); }
        }
    }

    #[test]
    fn a_prompt_takes_the_models_own_step_while_nothing_decodes() {
        let long = || request((0..1000).map(|i| i % 9 + 1).collect(), 2);
        let model = Mock { step: 512, ..Mock::new(2) };
        run(&model, vec![long()]);
        let prefills = |m: &Mock| m.calls.borrow().iter().filter(|c| c.starts_with("prefill")).cloned().collect::<Vec<_>>();
        assert_eq!(prefills(&model), ["prefill 0 0+512", "prefill 0 512+487"]);
        // another request decodes: it waits for no more than `Model::prefill_between` rows
        let model = Mock { step: 512, ..Mock::new(2) };
        run(&model, vec![request(vec![1, 2], 20), long()]);
        assert!(prefills(&model).iter().any(|c| c == "prefill 1 0+256"), "{:?}", prefills(&model));
        // a model with a smaller step keeps it
        let model = Mock { step: 128, ..Mock::new(2) };
        run(&model, vec![long()]);
        assert_eq!(prefills(&model)[0], "prefill 0 0+128");
    }

    #[test]
    fn a_full_batch_admits_the_longest_cached_prompt_first_unless_one_is_overdue() {
        let mut model = Mock::new(1);
        model.cached.insert(9, 256);
        let reqs = || vec![request(vec![5; 4], 1), request(vec![6; 10], 1), request(vec![7; 6], 1)];
        let mut order = Vec::new();
        let mut batch = Batch::new(&model, Duration::from_secs(3600));
        for (id, r) in reqs().into_iter().enumerate() { batch.submit(id as u64, r); }
        while !batch.is_idle() {
            batch.step(&mut |id, e| {
                if matches!(e, Event::Prefill(..)) && !order.contains(&id) { order.push(id); }
                true
            });
        }
        assert_eq!(order, vec![1, 0, 2]);
        let mut batch = Batch::new(&model, Duration::ZERO);
        for (id, r) in reqs().into_iter().enumerate() { batch.submit(id as u64, r); }
        let mut first = None;
        batch.step(&mut |id, _| {
            first.get_or_insert(id);
            true
        });
        assert_eq!(first, Some(0), "every request is overdue, so the oldest goes first");
    }

    #[test]
    fn requests_end_on_a_stop_id_the_length_limit_or_the_caller() {
        let model = Mock::new(2);
        let gens = run(&model, vec![request(vec![30, 31], 1000), request(vec![2], 3)]);
        assert_eq!(gens[&0].finish, FinishReason::Stop);
        assert_eq!(gens[&0].tokens.last(), Some(&STOP));
        assert_eq!((gens[&1].finish, gens[&1].tokens.len()), (FinishReason::Length, 3));
        let mut batch = Batch::new(&model, Duration::from_secs(3600));
        batch.submit(7, request(vec![4, 5], 100));
        let mut seen = 0;
        let mut finish = None;
        while !batch.is_idle() {
            batch.step(&mut |_, e| match e {
                Event::Token(_) => { seen += 1; seen < 2 }
                Event::Done(g) => { finish = Some((g.finish, g.tokens.len())); true }
                Event::Prefill(..) => true,
            });
        }
        assert_eq!(finish, Some((FinishReason::Caller, 2)));
    }

    #[test]
    fn sampled_output_does_not_depend_on_what_else_is_running() {
        let sampled = |p: Vec<u32>, seed: u64| {
            let mut r = request(p, 40);
            r.opts = Some(SampleOpts { temperature: 1.0, seed, ..SampleOpts::default() });
            r
        };
        let alone: Vec<Vec<u32>> = prompts().into_iter().enumerate()
            .map(|(i, p)| run(&Mock::new(4), vec![sampled(p, i as u64)]).remove(&0).unwrap().tokens)
            .collect();
        let together = run(&Mock::new(4), prompts().into_iter().enumerate().map(|(i, p)| sampled(p, i as u64)).collect());
        for (id, tokens) in alone.iter().enumerate() {
            assert_eq!(&together[&(id as u64)].tokens, tokens, "request {id}");
        }
        let greedy = run(&Mock::new(1), vec![request(prompts()[0].clone(), 40)]).remove(&0).unwrap().tokens;
        assert_ne!(alone[0], greedy, "sampling strays from the argmax");
    }

    #[test]
    fn a_prompt_past_the_context_is_refused_and_a_client_gone_mid_prompt_ends_its_request() {
        let model = Mock::new(2);
        let gens = run(&model, vec![request(vec![1; 5000], 4)]);
        assert_eq!((gens[&0].finish, gens[&0].tokens.len()), (FinishReason::Refused, 0));
        let mut batch = Batch::new(&model, Duration::from_secs(3600));
        batch.submit(1, request((0..1000).map(|i| i % 9 + 1).collect(), 4));
        let mut prefills = 0;
        let mut done = None;
        while !batch.is_idle() {
            batch.step(&mut |_, e| match e {
                Event::Prefill(..) => { prefills += 1; prefills < 2 }
                Event::Done(g) => { done = Some(g.finish); true }
                Event::Token(_) => true,
            });
        }
        assert_eq!((done, prefills), (Some(FinishReason::Caller), 2), "processing stops at the first chunk after");
    }

    #[test]
    fn a_processor_constrains_through_the_slot_logits() {
        struct OnlyOdd(usize);
        impl LogitProcessor for OnlyOdd {
            fn allows(&mut self, t: u32) -> bool { t % 2 == 1 }
            fn accept(&mut self, _: u32) { self.0 += 1; }
            fn finished(&self) -> bool { self.0 == 3 }
        }
        let model = Mock::new(2);
        let mut req = request(vec![1, 2, 3], 50);
        req.processor = Some(Box::new(OnlyOdd(0)));
        let gens = run(&model, vec![req, request(vec![9], 4)]);
        assert!(gens[&0].tokens.len() == 3 && gens[&0].tokens.iter().all(|t| t % 2 == 1), "{:?}", gens[&0].tokens);
        assert_eq!(gens[&0].finish, FinishReason::Complete);
    }

    #[test]
    fn a_request_without_memory_waits_for_another_to_end() {
        /// Memory for twenty rows.
        struct Small { of: Mock, held: RefCell<HashMap<usize, usize>>, most: Cell<usize> }
        impl Model for Small {
            fn context_capacity(&self) -> usize { self.of.context_capacity() }
            fn n_layers(&self) -> usize { self.of.n_layers() }
            fn hidden_dim(&self) -> usize { self.of.hidden_dim() }
            fn prefill(&self, t: &[u32], p: usize) { self.of.prefill(t, p) }
            fn forward_id(&self, t: u32, p: usize) -> u32 { self.of.forward_id(t, p) }
            fn max_slots(&self) -> usize { self.of.max_slots() }
            fn decode_slots(&self, steps: &[(usize, u32, usize)]) -> Option<Vec<u32>> {
                assert!(steps.iter().all(|s| self.held.borrow().get(&s.0).is_some_and(|&n| s.2 < n)), "a step past what was kept");
                self.of.decode_slots(steps)
            }
            fn reset_slot(&self, s: usize) { self.of.reset_slot(s) }
            fn prefill_slot(&self, s: usize, t: &[u32], p: usize) -> bool { self.of.prefill_slot(s, t, p) }
            fn with_slot(&self, s: usize, f: &mut dyn FnMut()) -> bool { self.of.with_slot(s, f) }
            fn hold_slot(&self, s: usize, rows: usize) -> bool {
                let mut h = self.held.borrow_mut();
                let all = h.values().sum::<usize>() + rows;
                if all > 20 { return false; }
                assert!(h.insert(s, rows).is_none(), "slot {s} was not released");
                self.most.set(self.most.get().max(h.len()));
                true
            }
            fn release_slot(&self, s: usize) { self.held.borrow_mut().remove(&s); }
        }
        let small = Small { of: Mock::new(4), held: Default::default(), most: Cell::new(0) };
        let ask = || vec![request(vec![1, 2, 3], 5), request(vec![9], 30), request(vec![4, 5], 6), request(vec![7, 7, 7, 7], 4), request(vec![8], 7)];
        let (got, want) = (run(&small, ask()), run(&Mock::new(4), ask()));
        assert_eq!((got[&1].finish, got[&1].tokens.len()), (FinishReason::Refused, 0));
        for i in [0, 2, 3, 4] { assert_eq!((&got[&i].tokens, got[&i].finish), (&want[&i].tokens, want[&i].finish), "request {i}"); }
        assert_eq!((small.most.get(), small.held.borrow().len()), (2, 0));
    }
}
