//! LTX 2.3's feature extractor: what the reference implementation's `DualLinearProjection` makes of the Gemma 3 12B states that its
//! `LTXAVTEModel` reads at every layer. Each token's state at each of the stack's 49 outputs (the embeddings, the
//! layers, the last one after the final norm) goes to unit RMS over the hidden width, the 49 states of a channel sit
//! side by side (channel major, layer fastest), and two linear layers turn the `49 * width` numbers into the video
//! connector's input (4096) and the audio connector's (2048), each input first scaled by `sqrt(out / width)`. The
//! rows the reference implementation keeps are the trailing ones the attention mask lets through; the connectors (the same ones LTX-2.5
//! runs, `crate::ltx::connector`) read the result.

use anyhow::{ensure, Context, Result};
use ojas_cpu::cpu_cnn::{gemm_nt, Act};
use ojas_formats::safetensors::SafeIndex;

use super::EPS;

pub const VIDEO_KEY: &str = "text_embedding_projection.video_aggregate_embed";
pub const AUDIO_KEY: &str = "text_embedding_projection.audio_aggregate_embed";

/// One `[n][k]` linear layer with its bias.
pub struct Linear {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub n: usize,
    pub k: usize,
}

/// The two projections of a checkpoint that holds them (the one-file LTX 2.3 checkpoint, or a text-encoder file that
/// carries them), read whole: for the reference on the CPU. The device reads the file's mapping instead.
pub struct Projection {
    pub video: Linear,
    pub audio: Linear,
}

/// The shapes of the two projections `(video width, audio width, inputs)`, from the header alone; the checkpoint's
/// two biases are required.
pub fn shapes(st: &SafeIndex) -> Result<(usize, usize, usize)> {
    let mut out = [(0, 0); 2];
    for (o, key) in out.iter_mut().zip([VIDEO_KEY, AUDIO_KEY]) {
        let w = st.shape(&format!("{key}.weight")).with_context(|| format!("{key}.weight is not in this file: it is not an LTX 2.3 checkpoint or a text encoder with its projection"))?;
        ensure!(w.len() == 2, "{key}.weight is {w:?}");
        ensure!(st.shape(&format!("{key}.bias")).is_ok_and(|b| b == [w[0]]), "{key}.bias is missing or not {} long", w[0]);
        *o = (w[0], w[1]);
    }
    ensure!(out[0].1 == out[1].1, "the two projections read {} and {} inputs", out[0].1, out[1].1);
    Ok((out[0].0, out[1].0, out[0].1))
}

impl Projection {
    pub fn open(path: &str) -> Result<Projection> {
        let st = SafeIndex::open_file(path)?;
        shapes(&st)?;
        let linear = |key: &str| -> Result<Linear> {
            let s = st.shape(&format!("{key}.weight"))?.to_vec();
            Ok(Linear { weight: st.read_f32(&format!("{key}.weight"))?, bias: st.read_f32(&format!("{key}.bias"))?, n: s[0], k: s[1] })
        };
        Ok(Projection { video: linear(VIDEO_KEY)?, audio: linear(AUDIO_KEY)? })
    }
}

/// The projections' input for `rows` rows of `layers` states of `width` each (`states`: `[rows][layers][width]`, what the
/// encoder returns): every state to unit RMS, laid out `[rows][width * layers]` channel major.
pub fn normalised(states: &[f32], rows: usize, layers: usize, width: usize) -> Vec<f32> {
    debug_assert_eq!(states.len(), rows * layers * width);
    let mut out = vec![0.0f32; states.len()];
    for (row, o) in states.chunks_exact(layers * width).zip(out.chunks_exact_mut(layers * width)) {
        for (l, state) in row.chunks_exact(width).enumerate() {
            let inv = 1.0 / (state.iter().map(|v| v * v).sum::<f32>() / width as f32 + EPS).sqrt();
            for (c, v) in state.iter().enumerate() {
                o[c * layers + l] = v * inv;
            }
        }
    }
    out
}

/// The gain a projection of `out` outputs applies to its input.
pub fn gain(out: usize, width: usize) -> f32 {
    (out as f32 / width as f32).sqrt()
}

/// `[rows][video + audio]`: the video connector's input then the audio connector's, per row (the layout of the
/// conditioning the reference implementation's `unprocessed_ltxav_embeds` carries).
pub fn project(p: &Projection, states: &[f32], rows: usize, layers: usize, width: usize) -> Result<Vec<f32>> {
    ensure!(states.len() == rows * layers * width && p.video.k == layers * width && p.audio.k == p.video.k, "states of {} values for {rows} rows of {layers} x {width} and projections of {} inputs", states.len(), p.video.k);
    let x = normalised(states, rows, layers, width);
    let run = |l: &Linear| -> Vec<f32> {
        let g = gain(l.n, width);
        let input: Vec<f32> = x.iter().map(|v| v * g).collect();
        let mut out = vec![0.0; rows * l.n];
        gemm_nt(&input, &l.weight, Some(&l.bias), rows, l.k, l.n, Act::None, std::thread::available_parallelism().map_or(1, |n| n.get()), &mut out);
        out
    };
    let (v, a) = (run(&p.video), run(&p.audio));
    Ok(v.chunks_exact(p.video.n).zip(a.chunks_exact(p.audio.n)).flat_map(|(v, a)| v.iter().chain(a).copied()).collect())
}

/// The trailing `attended` rows of `[rows][..]` values: what the reference implementation keeps of a left-padded prompt.
pub fn attended_rows(values: &[f32], rows: usize, attended: usize) -> &[f32] {
    let width = values.len() / rows;
    &values[(rows - attended.min(rows)) * width..]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_states_of_a_channel_sit_side_by_side() {
        // two layers of width 3: the first with RMS 2 (values 2), the second with RMS 1
        let x = normalised(&[2.0, 2.0, 2.0, 0.0, 3.0f32.sqrt(), 0.0], 1, 2, 3);
        let want = [1.0, 0.0, 1.0, 3.0f32.sqrt(), 1.0, 0.0];
        assert!(x.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-3), "{x:?}");
        assert_eq!(attended_rows(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3, 2), [3.0, 4.0, 5.0, 6.0]);
    }
}
