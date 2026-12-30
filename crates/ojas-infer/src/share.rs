//! How the rows of a step are shared between sequences that each have drafts to verify, and the
//! record that the choice rests on.

use std::time::Duration;

/// Most rows of a step that a cost is known for.
const ROWS: usize = 32;

/// What drafts of each confidence were worth, and what steps of each width take.
pub(crate) struct Share {
    /// decayed drafts reached and right, by the bin of their confidence
    seen: [[f64; 2]; Share::EDGES.len() + 1],
    /// decayed count and seconds of steps by their rows, and of all against the assumed ones
    step: [[f64; 2]; ROWS + 1],
    scale: [f64; 2],
    /// decayed count and seconds of drafts, by the sequences drafted for
    draft: [[f64; 2]; ROWS + 1],
    /// decayed tokens and seconds of drafted steps, by the sequences in them
    made: [[f64; 2]; ROWS + 1],
    /// plain steps since the last drafted one
    since: u32,
}

/// How often a request's drafts were right lately, against the chances their confidences gave them.
#[derive(Clone, Copy, Default)]
pub(crate) struct Luck { right: f64, meant: f64 }

impl Luck {
    /// Drafts imagined to have gone as they were meant to.
    const PRIOR: f64 = 4.0;

    fn times(&self) -> f64 { (self.right + Self::PRIOR) / (self.meant + Self::PRIOR) }

    /// Of its verified drafts `right` were right. Those after the first wrong one say nothing.
    pub fn note(&mut self, share: &Share, drafts: &[f32], right: usize) {
        for (j, &p) in drafts.iter().enumerate().take(right + 1) {
            self.right = 0.95 * self.right + (j < right) as u32 as f64;
            self.meant = 0.95 * self.meant + share.chance(p);
        }
    }
}

impl Default for Share {
    fn default() -> Share {
        Share { seen: Default::default(), step: [[0.0; 2]; ROWS + 1], scale: [2.0, 2.0], draft: [[0.0; 2]; ROWS + 1], made: [[0.0; 2]; ROWS + 1], since: 0 }
    }
}

impl Share {
    const EDGES: [f64; 8] = [0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95, 0.99];
    /// How often a draft of each bin is right once those before it are, until the record says it.
    const RIGHT: [f64; 9] = [0.2, 0.25, 0.35, 0.5, 0.62, 0.77, 0.84, 0.93, 0.992];
    const PRIOR: f64 = 12.0;
    /// Plain steps after which drafts that did not pay are tried again.
    const RETRY: u32 = 32;

    fn bin(p: f64) -> usize { Self::EDGES.iter().filter(|&&e| p >= e).count() }

    fn chance(&self, p: f32) -> f64 {
        let b = Self::bin(p as f64);
        (self.seen[b][1] + Self::PRIOR * Self::RIGHT[b]) / (self.seen[b][0] + Self::PRIOR)
    }

    /// Assumed milliseconds of a step: a line up to eight rows, a jump and a line after it.
    fn assumed(rows: usize) -> f64 {
        match rows { 0 | 1 => 10.2, 2..=8 => 12.0 + 0.19 * (rows - 2) as f64, _ => 15.5 + 0.2 * (rows - 9) as f64 }
    }

    /// Seconds a step of `rows` rows takes.
    fn step_s(&self, rows: usize) -> f64 {
        let [n, t] = self.step[rows.min(ROWS)];
        (t + 2e-3 * Self::assumed(rows) * self.scale[1] / self.scale[0]) / (n + 2.0)
    }

    fn draft_s(&self, users: usize) -> f64 {
        let [n, t] = self.draft[users.min(ROWS)];
        let assumed = 1.8 * users.div_ceil(4) as f64;
        (t + 2e-3 * assumed * self.scale[1] / self.scale[0]) / (n + 2.0)
    }

    /// The time of a step of `rows` rows for `users` sequences, with the drafts before it.
    pub fn expects(&self, users: usize, rows: usize, drafted: bool) -> Duration {
        Duration::from_secs_f64(1.1 * (self.step_s(rows) + if drafted { self.draft_s(users) } else { 0.0 }))
    }

    /// The most rows, of `from` to `most`, whose step takes no longer than `time`.
    pub fn rows_in(&self, time: Duration, from: usize, most: usize) -> usize {
        (from + 1..=most).rev().find(|&n| self.expects(0, n, false) <= time).unwrap_or(from)
    }

    /// Rows of a sequence's block, its own token's included: the more there are, the shorter, so that
    /// one step takes all of them. A second pass costs more than the choice among more drafts brings.
    pub fn block(users: usize, room: usize) -> usize { (room / users.max(1)).clamp(2, 8) }

    /// Whether drafts for `users` sequences are worth making, where a step takes `each` of them.
    pub fn pays_in(&self, users: usize, each: usize) -> bool {
        let [tokens, seconds] = self.made[users.min(ROWS)];
        let plain = each as f64 / self.step_s(each);
        // a few steps imagined beside the first ones, which say little
        let prior = 4.0 * (self.step_s(each) + self.draft_s(users));
        self.since >= Self::RETRY || tokens + 1.2 * plain * prior > 1.02 * plain * (seconds + prior)
    }

    #[cfg(test)]
    fn pays(&self, users: usize) -> bool { self.pays_in(users, users) }

    pub fn plain(&mut self) { self.since += 1; }

    /// How many leading drafts of each sequence to verify in a step with room for `room` rows, one
    /// of which each sequence has anyway: the likeliest to count, as many as bring the most tokens
    /// a second. A draft counts when all before it are right too, so a sequence's come in order.
    pub fn choose(&self, drafts: &[Vec<f32>], room: usize) -> Vec<usize> {
        let users = drafts.len();
        let mut all: Vec<(f64, usize)> = Vec::new();
        for (u, d) in drafts.iter().enumerate() {
            let mut joint = 1.0;
            for &p in d { joint *= self.chance(p); all.push((joint, u)); }
        }
        // stable, so equal chances stay in their sequence's order
        all.sort_by(|a, b| b.0.total_cmp(&a.0));
        all.truncate(room.saturating_sub(users));
        let before = self.draft_s(users);
        let (mut made, mut best) = (users as f64, (0.0, 0));
        for n in 0..=all.len() {
            if n > 0 { made += all[n - 1].0; }
            let rate = made / (before + self.step_s(users + n));
            if rate > best.0 { best = (rate, n); }
        }
        let mut take = vec![0; users];
        for &(_, u) in &all[..best.1] { take[u] += 1; }
        take
    }

    /// The same by a bar instead of by rates: a sequence's drafts are taken while the chance that all of them up
    /// to there are right is above half of what the sequences' own rows are of the step's. Too many for it, and the likeliest stay.
    pub fn above(&self, drafts: &[Vec<f32>], luck: &[&Luck], room: usize) -> Vec<usize> {
        let users = drafts.len();
        let bar = 0.5 * users as f64 / room.max(1) as f64;
        let mut all: Vec<(f64, usize)> = Vec::new();
        for (u, d) in drafts.iter().enumerate() {
            let mut joint = 1.0;
            for &p in d {
                joint *= (self.chance(p) * luck[u].times()).min(0.995);
                if joint <= bar { break; }
                all.push((joint, u));
            }
        }
        all.sort_by(|a, b| b.0.total_cmp(&a.0));
        all.truncate(room.saturating_sub(users));
        let mut take = vec![0; users];
        for (_, u) in all { take[u] += 1; }
        take
    }

    /// A sequence's verified drafts by their confidences, and how many of them were right.
    pub fn verified(&mut self, drafts: &[f32], right: usize) {
        for (j, &p) in drafts.iter().enumerate().take(right + 1) {
            let b = &mut self.seen[Self::bin(p as f64)];
            *b = [0.99 * b[0] + 1.0, 0.99 * b[1] + (j < right) as u32 as f64];
        }
    }

    /// A step of `rows` rows took `s`.
    pub fn stepped(&mut self, rows: usize, s: Duration) {
        let s = s.as_secs_f64();
        put(&mut self.step[rows.min(ROWS)], [1.0, s]);
        put(&mut self.scale, [1.0, 1e3 * s / Self::assumed(rows)]);
    }

    /// Drafts for `users` sequences took `draft`, and with the step after them gave `tokens`.
    pub fn drafted(&mut self, users: usize, draft: Duration, step: Duration, tokens: usize) {
        put(&mut self.draft[users.min(ROWS)], [1.0, draft.as_secs_f64()]);
        put(&mut self.made[users.min(ROWS)], [tokens as f64, (draft + step).as_secs_f64()]);
        self.since = 0;
    }
}

fn put(a: &mut [f64; 2], v: [f64; 2]) { *a = [0.95 * a[0] + v[0], 0.95 * a[1] + v[1]]; }

/// What the steps of a batch did and where their time went.
#[derive(Clone, Copy, Debug)]
pub struct Counts {
    /// Decode steps, those with drafts among them, the rows of all, and the tokens kept.
    pub steps: u64,
    pub drafted: u64,
    pub rows: u64,
    pub tokens: u64,
    /// Rows that verified a draft, and those of them that were right.
    pub drafts: u64,
    pub right: u64,
    /// Time in prompts, in drafts, in decode steps, and between the scheduler's steps while
    /// requests are there.
    pub prompt: Duration,
    pub draft: Duration,
    pub step: Duration,
    pub between: Duration,
    /// Time in prompts while other sequences could have decoded.
    pub held: Duration,
    /// Requests admitted, and the time they waited for a slot.
    pub admitted: u64,
    pub queued: Duration,
    /// Turns with prompt rows beside a decode step, by their length in 5 ms, and the longest.
    pub turns: [u32; 80],
    pub longest: Duration,
}

impl Default for Counts {
    fn default() -> Counts {
        let (d, n) = (Duration::ZERO, 0);
        Counts { steps: n, drafted: n, rows: n, tokens: n, drafts: n, right: n, prompt: d, draft: d, step: d, between: d, held: d, admitted: n, queued: d, turns: [0; 80], longest: d }
    }
}

impl Counts {
    /// A decode step ended `t` after the last one, with prompt rows between them.
    pub(crate) fn turn(&mut self, t: Duration) {
        self.turns[(t.as_millis() as usize / 5).min(79)] += 1;
        self.longest = self.longest.max(t);
    }

    /// The length that this share of those turns stays under, to 5 ms.
    fn turns_under(&self, share: f64) -> usize {
        let (all, mut n) = (self.turns.iter().sum::<u32>() as f64, 0.0);
        5 * self.turns.iter().position(|&c| { n += c as f64; n >= share * all }).map_or(0, |i| i + 1)
    }
}

impl std::fmt::Display for Counts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let n = self.steps.max(1) as f64;
        write!(f, "{} steps ({} drafted): {:.2} rows and {:.2} tokens each, {} of {} drafts right; {:.3} s in prompts ({:.3} s of it with others ready), {:.3} s in drafts, {:.3} s in steps, {:.3} s between; {} requests queued {:.3} s",
            self.steps, self.drafted, self.rows as f64 / n, self.tokens as f64 / n, self.right, self.drafts, self.prompt.as_secs_f64(), self.held.as_secs_f64(),
            self.draft.as_secs_f64(), self.step.as_secs_f64(), self.between.as_secs_f64(), self.admitted, self.queued.as_secs_f64())?;
        let turns: u32 = self.turns.iter().sum();
        if turns == 0 { return Ok(()); }
        write!(f, "; {turns} turns with prompt rows: half under {} ms, 95% under {} ms, longest {:.0} ms", self.turns_under(0.5), self.turns_under(0.95), 1e3 * self.longest.as_secs_f64())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sure_drafts_fill_the_step_and_unsure_ones_do_not() {
        let s = Share::default();
        assert_eq!(s.choose(&vec![vec![0.995; 3]; 4], 16), [3; 4]);
        assert_eq!(s.choose(&vec![vec![0.1; 3]; 8], 16), [0; 8]);
        assert!(s.choose(&vec![vec![0.995; 7]; 2], 16).iter().sum::<usize>() >= 6);
    }

    #[test]
    fn the_least_likely_are_dropped_first_and_none_is_skipped() {
        let s = Share::default();
        // 8 sequences leave 8 rows for 24 drafts
        let mut d = vec![vec![0.3; 3]; 8];
        d[2] = vec![0.995; 3];
        d[5] = vec![0.97, 0.995, 0.995];
        d[6] = vec![0.1, 0.995, 0.995];
        let take = s.choose(&d, 16);
        assert!(take.iter().sum::<usize>() <= 8);
        assert_eq!((take[2], take[5], take[6]), (3, 3, 0));
        // no room beyond each one's own row
        assert_eq!(s.choose(&d, 8), [0; 8]);
    }

    #[test]
    fn the_record_outweighs_the_first_guess() {
        let mut s = Share::default();
        for _ in 0..200 { s.verified(&[0.995], 0); }
        // one in eight is right now: that still pays for a first row at 0.2 ms, not for a second
        assert_eq!(s.choose(&vec![vec![0.995; 3]; 4], 16), [1; 4]);
        for _ in 0..600 { s.verified(&[0.995; 3], 3); }
        assert_eq!(s.choose(&vec![vec![0.995; 3]; 4], 16), [3; 4]);
        // a card on which a wide step costs far more keeps to eight rows
        for _ in 0..100 { s.stepped(16, Duration::from_millis(60)); s.stepped(8, Duration::from_millis(13)); }
        for r in 9..16 { for _ in 0..100 { s.stepped(r, Duration::from_millis(60)); } }
        assert!(s.choose(&vec![vec![0.995; 3]; 4], 16).iter().sum::<usize>() <= 4);
    }

    #[test]
    fn a_step_begun_late_has_fewer_rows() {
        let s = Share::default();
        let ms = Duration::from_millis;
        assert_eq!(s.rows_in(ms(1000), 4, 16), 16);
        assert_eq!(s.rows_in(Duration::ZERO, 4, 16), 4);
        let some = s.rows_in(s.expects(0, 9, false), 4, 16);
        assert!((9..16).contains(&some), "{some}");
    }

    #[test]
    fn drafts_above_the_bar_are_taken_by_each_ones_luck() {
        let s = Share::default();
        let (usual, mut bad) = (Luck::default(), Luck::default());
        for _ in 0..30 { bad.note(&s, &[0.995], 0); }
        // eight of sixteen rows are the sequences' own: the bar is a quarter
        assert_eq!(s.above(&vec![vec![0.995; 3]; 4], &[&usual; 4], 16), [3; 4]);
        assert_eq!(s.above(&vec![vec![0.6; 3]; 8], &[&usual; 8], 16), [1; 8], "a half is above it and a quarter is not");
        assert_eq!(s.above(&vec![vec![0.995; 3]; 2], &[&usual, &bad], 16), [3, 1]);
        // eight rows for sixteen likely drafts
        assert_eq!(s.above(&vec![vec![0.97; 2]; 8], &[&usual; 8], 16).iter().sum::<usize>(), 8);
        assert_eq!(s.above(&vec![vec![0.995; 3]; 8], &[&usual; 8], 8), [0; 8]);
    }

    #[test]
    fn drafts_that_do_not_pay_stop_and_are_tried_again() {
        let mut s = Share::default();
        let ms = Duration::from_millis;
        assert!(s.pays(4));
        for _ in 0..40 { s.stepped(4, ms(12)); }
        for _ in 0..40 { s.drafted(4, ms(3), ms(13), 4); }
        assert!(!s.pays(4) && s.pays(8), "each number of sequences has its own record");
        for _ in 0..Share::RETRY { s.plain(); }
        assert!(s.pays(4));
        for _ in 0..40 { s.drafted(4, ms(3), ms(13), 9); }
        assert!(s.pays(4));
        assert_eq!([1, 2, 3, 4, 8].map(|n| Share::block(n, 16)), [8, 8, 5, 4, 2]);
        assert_eq!([1, 4, 8].map(|n| Share::block(n, 24)), [8, 6, 3]);
    }
}
