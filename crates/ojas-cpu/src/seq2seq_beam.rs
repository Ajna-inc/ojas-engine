//! Beam search for an encoder-decoder, with the reference generator's rules, so
//! the same weights give the same tokens: every step ranks the `2 × beams` best
//! continuations; one that ends its sentence within the best `beams` becomes a
//! finished hypothesis scored by its summed log-probability over its length to
//! the power `length_penalty`; the search stops once `beams` hypotheses are
//! finished and no open one can still beat the worst of them.
//!
//! The decoder is a closure, so the search knows nothing of the model.

pub struct BeamOpts {
    pub beams: usize,
    /// Most tokens generated, the end token included.
    pub max_new: usize,
    pub length_penalty: f32,
}

pub struct BeamOutput {
    /// The best hypothesis, without the start and end tokens.
    pub tokens: Vec<u32>,
    /// Its summed log-probability over its length to the power of the penalty.
    pub score: f64,
    /// Decoder steps run.
    pub steps: usize,
}

/// The finished hypotheses of a search: the best `beams` seen.
struct Finished {
    beams: usize,
    hyps: Vec<(f64, Vec<u32>)>,
    worst: f64,
}

impl Finished {
    fn add(&mut self, tokens: Vec<u32>, sum_logprobs: f32, length: usize, penalty: f32) {
        let score = sum_logprobs as f64 / (length as f64).powf(penalty as f64);
        if self.hyps.len() >= self.beams && score <= self.worst { return; }
        self.hyps.push((score, tokens));
        if self.hyps.len() > self.beams {
            let lowest = (0..self.hyps.len()).min_by(|a, b| self.hyps[*a].0.total_cmp(&self.hyps[*b].0)).expect("not empty");
            self.hyps.remove(lowest);
            self.worst = self.hyps.iter().map(|h| h.0).fold(f64::INFINITY, f64::min);
        } else {
            self.worst = self.worst.min(score);
        }
    }

    /// Whether no open hypothesis can still beat the worst finished one, given the
    /// best open sum of log-probabilities at `length` tokens.
    fn settled(&self, best_sum: f32, length: usize, penalty: f32) -> bool {
        self.hyps.len() >= self.beams && self.worst >= best_sum as f64 / (length as f64).powf(penalty as f64)
    }
}

fn log_softmax(logits: &mut [f32]) {
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let lse = mx + logits.iter().map(|l| (l - mx).exp()).sum::<f32>().ln();
    for l in logits.iter_mut() { *l -= lse; }
}

/// The `n` highest of `scores`, best first, as `(score, index)`; equal scores keep index order.
fn top(scores: impl Iterator<Item = f32>, n: usize) -> Vec<(f32, usize)> {
    let mut best: Vec<(f32, usize)> = Vec::with_capacity(n + 1);
    for (i, s) in scores.enumerate() {
        if best.len() == n && s <= best[n - 1].0 { continue; }
        let at = best.partition_point(|b| b.0 >= s);
        best.insert(at, (s, i));
        best.truncate(n);
    }
    best
}

/// Search from `start`. `step(parents, tokens)` feeds each hypothesis its next
/// token and returns its logits: `parents[i]` is the hypothesis of the previous
/// call that hypothesis `i` continues, and the first call has the one parent 0.
/// A vocabulary must hold at least `2 × beams` tokens.
pub fn beam_search(o: &BeamOpts, start: u32, eos: u32, mut step: impl FnMut(&[usize], &[u32]) -> Vec<Vec<f32>>) -> BeamOutput {
    let beams = o.beams.max(1);
    let mut finished = Finished { beams, hyps: Vec::new(), worst: f64::INFINITY };
    // Open hypotheses: tokens after the start token, and their summed log-probability.
    let mut open: Vec<(Vec<u32>, f32)> = vec![(Vec::new(), 0.0)];
    let (mut parents, mut tokens) = (vec![0usize], vec![start]);
    let (mut steps, mut settled) = (0, false);
    while steps < o.max_new && !settled {
        let mut logits = step(&parents, &tokens);
        steps += 1;
        let vocab = logits[0].len();
        assert!(vocab >= 2 * beams, "a vocabulary of {vocab} is too small for {beams} beams");
        for (row, (_, sum)) in logits.iter_mut().zip(&open) {
            log_softmax(row);
            for l in row.iter_mut() { *l += sum; }
        }
        let ranked = top(logits.iter().flatten().copied(), 2 * beams);
        let mut next: Vec<(Vec<u32>, f32)> = Vec::with_capacity(beams);
        (parents, tokens) = (Vec::with_capacity(beams), Vec::with_capacity(beams));
        for (rank, &(score, flat)) in ranked.iter().enumerate() {
            let (parent, token) = (flat / vocab, (flat % vocab) as u32);
            if token == eos {
                // An ending outside the best `beams` continuations is dropped, not kept open.
                if rank < beams { finished.add(open[parent].0.clone(), score, steps, o.length_penalty); }
                continue;
            }
            let mut hyp = open[parent].0.clone();
            hyp.push(token);
            next.push((hyp, score));
            parents.push(parent);
            tokens.push(token);
            if next.len() == beams { break; }
        }
        open = next;
        settled = finished.settled(ranked[0].0, steps, o.length_penalty);
    }
    if !settled {
        for (hyp, sum) in open {
            let length = hyp.len();
            finished.add(hyp, sum, length.max(1), o.length_penalty);
        }
    }
    // The best score; among equals, the one finished last.
    let (score, tokens) = finished.hyps.into_iter().reduce(|best, h| if h.0 >= best.0 { h } else { best }).expect("a hypothesis");
    BeamOutput { tokens, score, steps }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EOS: u32 = 0;

    /// A decoder whose logits depend only on the last token: `table[last]`.
    fn markov(table: &[Vec<f32>]) -> impl FnMut(&[usize], &[u32]) -> Vec<Vec<f32>> + '_ {
        |_, tokens| tokens.iter().map(|t| table[*t as usize].clone()).collect()
    }

    fn ln(p: &[f32]) -> Vec<f32> { p.iter().map(|x| x.max(1e-30).ln()).collect() }

    /// A vocabulary of twelve: tokens 4.. share what probability the first four leave.
    fn row(first: [f32; 4]) -> Vec<f32> {
        let rest = (1.0 - first.iter().sum::<f32>()) / 8.0;
        let mut p = first.to_vec();
        p.extend([rest; 8]);
        ln(&p)
    }

    #[test]
    fn the_likeliest_sentence_wins_over_the_likeliest_first_token() {
        // From the start (token 1): 2 is likelier than 3, but 2 then spreads thin while 3 ends at once.
        let mut table = vec![row([0.0; 4]); 12];
        table[1] = row([0.0, 0.0, 0.55, 0.45]);
        table[2] = row([0.1, 0.0, 0.0, 0.0]);
        table[3] = row([0.96, 0.0, 0.0, 0.0]);
        let greedy = beam_search(&BeamOpts { beams: 1, max_new: 8, length_penalty: 1.0 }, 1, EOS, markov(&table));
        assert_eq!(greedy.tokens[0], 2);
        let out = beam_search(&BeamOpts { beams: 3, max_new: 8, length_penalty: 1.0 }, 1, EOS, markov(&table));
        assert_eq!(out.tokens, vec![3]);
        // ln(0.45 × 0.96) over two tokens: 3 and the end.
        assert!((out.score - (0.45f64 * 0.96).ln() / 2.0).abs() < 1e-5, "{}", out.score);
    }

    #[test]
    fn a_search_that_never_ends_stops_at_its_budget() {
        // Every token is followed by itself or its neighbour; the end has no probability.
        let table: Vec<Vec<f32>> = (0..12).map(|t| {
            let mut p = vec![1e-9f32; 12];
            p[0] = 0.0;
            p[t.max(1)] = 0.6;
            p[(t.max(1) % 11) + 1] = 0.4;
            ln(&p)
        }).collect();
        let out = beam_search(&BeamOpts { beams: 4, max_new: 6, length_penalty: 1.0 }, 1, EOS, markov(&table));
        assert_eq!(out.steps, 6);
        assert_eq!(out.tokens, vec![1; 6]);
    }

    #[test]
    fn hypotheses_follow_their_parents() {
        // The decoder is told which hypothesis each one continues; rebuild the histories from that
        // alone and check them against the tokens fed.
        let table: Vec<Vec<f32>> = (0..12).map(|t| row([0.02, 0.3 + 0.01 * t as f32, 0.25, 0.2])).collect();
        let mut histories: Vec<Vec<u32>> = vec![Vec::new()];
        let mut seen = std::collections::HashSet::new();
        let mut fed = Vec::new();
        let out = beam_search(&BeamOpts { beams: 3, max_new: 5, length_penalty: 1.0 }, 1, EOS, |parents, tokens| {
            histories = parents.iter().zip(tokens).map(|(p, t)| {
                let mut h = histories[*p].clone();
                h.push(*t);
                h
            }).collect();
            seen.extend(histories.iter().cloned());
            fed.push(tokens.to_vec());
            tokens.iter().map(|t| table[*t as usize].clone()).collect()
        });
        assert_eq!(fed[0], vec![1]);
        assert!(fed[1..].iter().all(|f| f.len() == 3));
        // A finished answer was fed whole before its end was chosen; an open one all but its last token.
        let whole: Vec<u32> = std::iter::once(1).chain(out.tokens.iter().copied()).collect();
        assert!(seen.contains(&whole) || seen.contains(&whole[..whole.len() - 1]), "{:?} was never decoded", out.tokens);
    }

    #[test]
    fn a_longer_sentence_needs_a_better_average_under_the_penalty() {
        // Ending at once has log-probability ln 0.3; going on through 2 ends with ln(0.7 × 0.9) over two.
        let mut table = vec![row([0.0; 4]); 12];
        table[1] = row([0.3, 0.0, 0.7, 0.0]);
        table[2] = row([0.9, 0.0, 0.0, 0.0]);
        let run = |penalty| beam_search(&BeamOpts { beams: 2, max_new: 8, length_penalty: penalty }, 1, EOS, markov(&table)).tokens;
        assert_eq!(run(1.0), vec![2]);
        // With no length normalisation the sums compare directly: ln 0.63 still beats ln 0.3.
        assert_eq!(run(0.0), vec![2]);
        table[2] = row([0.4, 0.0, 0.0, 0.0]);
        let run = |penalty| beam_search(&BeamOpts { beams: 2, max_new: 8, length_penalty: penalty }, 1, EOS, markov(&table)).tokens;
        // ln 0.28 < ln 0.3 as sums, but halved it is the better average.
        assert_eq!(run(0.0), Vec::<u32>::new());
        assert_eq!(run(1.0), vec![2]);
    }

    #[test]
    fn the_best_are_ranked_and_ties_keep_their_order() {
        assert_eq!(top([1.0, 5.0, 3.0, 5.0, 2.0].into_iter(), 3), vec![(5.0, 1), (5.0, 3), (3.0, 2)]);
        assert_eq!(top([1.0, 2.0].into_iter(), 5), vec![(2.0, 1), (1.0, 0)]);
    }
}
