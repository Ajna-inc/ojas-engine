//! The prompt enhancer's parts that need no device: what the language model is told, the
//! size a picture is shown to it at, and how its next token is chosen.

use super::sampler::Noise;

/// What the model is asked to do with a request alone.
pub const WRITE_FROM_TEXT: &str = "You write prompts for a model that generates a short video with sound. Expand the user's request into one paragraph of 120 to 200 words that describes the clip in the present tense. Begin with the kind of shot and the camera's viewpoint, then the subject and its appearance, the setting and the light. Then tell what happens, in order: each action, how the camera moves, and what is heard at that moment (ambient sound, effects, music, and any speech in quotation marks). Describe only what can be seen and heard. Keep everything the user asked for and add nothing that contradicts it. Write the paragraph and nothing else.";

/// The same, when the clip starts from a picture the model can see.
pub const WRITE_FROM_PICTURE: &str = "You write prompts for a model that generates a short video with sound, whose first frame is the picture shown. Using the picture and the user's request, write one paragraph of 120 to 200 words in the present tense. Begin with the kind of shot and the camera's viewpoint as they are in the picture, then the subject and its appearance, the setting and the light, faithful to the picture. Then tell what happens next, in order, as one continuous take: each action, how the camera moves, and what is heard at that moment (ambient sound, effects, music, and any speech in quotation marks). Do not change who or what the picture shows. Keep everything the user asked for. Write the paragraph and nothing else.";

/// Image tokens a picture may take; a token covers 48x48 pixels.
pub const PICTURE_TOKENS: usize = 280;
pub const PATCH: usize = 48;

/// `(height, width)` to show a picture at: its own shape, multiples of 48, as large as the
/// token budget allows.
pub fn picture_size(height: usize, width: usize) -> (usize, usize) {
    let budget = (PICTURE_TOKENS * PATCH * PATCH) as f64;
    let factor = (budget / (height * width) as f64).sqrt();
    let longest = PICTURE_TOKENS * PATCH;
    let side = |v: usize| (factor * v as f64 / PATCH as f64).floor() as usize * PATCH;
    let (h, w) = (side(height), side(width));
    if h == 0 {
        (PATCH, (width / height.max(1) * PATCH).min(longest))
    } else if w == 0 {
        ((height / width.max(1) * PATCH).min(longest), PATCH)
    } else {
        (h, w)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Sampling {
    /// 0 takes the likeliest token
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    /// tokens under this share of the likeliest one's probability are dropped
    pub min_p: f32,
    /// divides the positive logits of tokens already seen, multiplies the negative ones
    pub repetition_penalty: f32,
}

impl Default for Sampling {
    fn default() -> Self {
        Sampling { temperature: 0.7, top_k: 64, top_p: 0.95, min_p: 0.05, repetition_penalty: 1.15 }
    }
}

/// The next token. `seen` marks the tokens of the sequence so far.
pub fn next_token(logits: &mut [f32], seen: &[bool], s: &Sampling, noise: &mut Noise) -> usize {
    for (l, _) in logits.iter_mut().zip(seen).filter(|(_, seen)| **seen) {
        *l = if *l < 0.0 { *l * s.repetition_penalty } else { *l / s.repetition_penalty };
    }
    let mut ids: Vec<usize> = (0..logits.len()).collect();
    let k = if s.temperature > 0.0 { s.top_k.clamp(1, ids.len()) } else { 1 };
    let by_logit = |a: &usize, b: &usize| logits[*b].total_cmp(&logits[*a]).then(a.cmp(b));
    if k < ids.len() {
        ids.select_nth_unstable_by(k - 1, by_logit);
        ids.truncate(k);
    }
    ids.sort_unstable_by(by_logit);
    if k == 1 {
        return ids[0];
    }
    let top = logits[ids[0]];
    let mut p: Vec<f64> = ids.iter().map(|&i| f64::from((logits[i] - top) / s.temperature).exp()).collect();
    // min-p, then top-p over what is left: both cut the tail of the sorted list
    let kept = p.iter().take_while(|&&v| v >= f64::from(s.min_p)).count().max(1);
    p.truncate(kept);
    let total: f64 = p.iter().sum();
    let mut before = 0.0;
    let nucleus = p.iter().take_while(|&&v| {
        let inside = before < f64::from(s.top_p) * total;
        before += v;
        inside
    });
    let nucleus = nucleus.count().max(1);
    p.truncate(nucleus);
    let mut left = noise.uniform() * p.iter().sum::<f64>();
    for (i, v) in p.iter().enumerate() {
        left -= v;
        if left <= 0.0 {
            return ids[i];
        }
    }
    ids[p.len() - 1]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pictures_keep_their_shape_within_the_budget() {
        let (h, w) = picture_size(720, 1280);
        assert!(h % 48 == 0 && w % 48 == 0 && (h / 48) * (w / 48) <= PICTURE_TOKENS);
        assert_eq!((h, w), (576, 1056));
        assert_eq!(picture_size(2000, 1), (13440, 48));
    }

    #[test]
    fn greedy_takes_the_likeliest_and_seen_tokens_are_penalised() {
        let s = Sampling { temperature: 0.0, ..Sampling::default() };
        let mut noise = Noise::new(1);
        assert_eq!(next_token(&mut [1.0, 3.0, 2.9], &[false; 3], &s, &mut noise), 1);
        assert_eq!(next_token(&mut [1.0, 3.0, 2.9], &[false, true, false], &s, &mut noise), 2);
    }

    #[test]
    fn sampling_never_takes_a_token_the_filters_dropped() {
        let s = Sampling { repetition_penalty: 1.0, ..Sampling::default() };
        let mut noise = Noise::new(9);
        let mut counts = [0usize; 3];
        for _ in 0..2000 {
            counts[next_token(&mut [5.0, 4.8, -5.0], &[false; 3], &s, &mut noise)] += 1;
        }
        assert!(counts[0] > counts[1] && counts[1] > 500 && counts[2] == 0, "{counts:?}");
    }

}
