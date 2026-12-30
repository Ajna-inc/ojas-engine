# Audio-token text to speech on the card: speed

Veena (3B) and Svara-TTS v1 (3.3B) are Llama-style decoders that emit SNAC codes; the codes are turned
into audio by the 24 kHz SNAC decoder. This note records what was done to make that path fast on one
RTX 3090 Ti (936 GB/s), how it was measured, and what did not pay.

## Result

Test sentence: the 27-character Hindi greeting used by `ojas tts-llm`, 260 generated tokens (37 frames,
3.16 s of audio), sampling at the model defaults (Veena 0.4 / 0.9 / 1.05, Svara 0.75 / 0.9 / 1.1).
Each Ojas row is the median of 7 warm runs inside an exclusive window of the card (no other CUDA
process, utilisation sampled once a second: 100 % during the run). The reference is the
transformers + `snac` packages in bfloat16, `generate` with sampling, median of 7 warm runs, in an
exclusive window as well. "Whole path" is language model plus SNAC decode.

| Model | Path | LM tokens/s | Real-time factor (whole path) | First sound | Card memory | Host RSS peak |
|---|---|---|---|---|---|---|
| Veena | reference bf16 (no streaming) | 85.0 | 1.03x | 3.06 s (whole clip) | 7.75 GB | n/a |
| Veena | Ojas bf16 | 139.9 | 1.70x | 203 ms | 6.1 GB | 0.68 GB |
| Veena | Ojas int8 | 224.7 | 2.73x | 154 ms | 3.4 GB | 0.68 GB |
| Veena | Ojas int4 | 331.2 | 4.02x | 102 ms | 2.1 GB | 0.69 GB |
| Veena | Ojas int4e | 312.0 | 3.79x | 109 ms | 2.3 GB | 0.69 GB |
| Svara | reference bf16 (no streaming) | 85.5 | 1.04x | 3.05 s (whole clip) | 6.8 GB | n/a |
| Svara | Ojas bf16 | 138.6 | 1.68x | 218 ms | 6.1 GB | 0.68 GB |
| Svara | Ojas int8 | 220.7 | 2.68x | 173 ms | 3.4 GB | 0.68 GB |
| Svara | Ojas int4 | 323.8 | 3.93x | 114 ms | 2.1 GB | 0.69 GB |
| Svara | Ojas int4e | 306.4 | 3.72x | 121 ms | 2.3 GB | 0.69 GB |

`int4e` is `int4` with the first two and last two layers kept in int8.

Against the reference framework: int4 is 3.9x (Veena) and 3.8x (Svara) in real-time factor and 3.9x / 3.8x in tokens per
second (int4e 3.7x / 3.6x); int8 is 2.6x; bf16 is 1.65x (the bf16 weights are at 93 % of the 150 tokens/s bandwidth
ceiling, so bf16 cannot reach 2x on this card). First sound is measured from the start of the request
(prefill included) to the first PCM chunk; the reference framework as run here does not stream, so its first sound is
the whole clip. The the reference framework SNAC decode is 5 ms warm (0.3 s on the first call).

Numbers taken while other programs used the card (an earlier shared-card run and the nsys profiles)
are marked as such in the commit messages and are not used in the table.

## What changed, in order of gain

1. **4-bit layer weights** (`--tts-quant int4`). Two's-complement nibbles, a bfloat16 scale per 64 inputs
   chosen from five clipping levels for the least squared error, the audio rows of the head kept in int8
   and the input embedding in bfloat16. The nibbles are laid out so that one lane reads 16 bytes and the
   shared-memory reads of the input are consecutive across lanes (no bank conflicts), and the 16 scales
   of a 1024-value step are stored in lane order. 224.7 -> 331.2 tokens/s over int8.
2. **One-token matrix-vector kernels.** The input is staged once per block in shared memory as bfloat16
   (and normalised there when the matrix follows a norm), the first weight requests are issued before
   that so they overlap it, and two requests per lane stay in flight (four was slower: register
   pressure). int8 dot products sum the integer times the input and apply the group scale once per
   16 values. Median kernel times, int8: qkv 32 -> 23 us; int4 gate+up 45.5 -> 39.4 us.
3. **Attention for one token** is one kernel: the rotation of the query and key heads and the cache
   write are folded in (the query heads that share a key head write the same values), one key per
   thread for the scores and 16 position groups for the value sum. 13.7 us (rotation plus attention)
   -> 8.7 us per layer.
4. **Token choice on the card** is parallel: the nucleus end and the draw are found with a block scan
   instead of a one-thread loop. 94 -> 25 us per token.
5. **Prompt chunks** normalise once per chunk instead of once per output row: 446 -> 218 us for gate+up in
   a chunk of 8; prefill for Veena int8 51 -> 35 ms, int4 23 ms, Svara int4 35 ms.
6. **First sound.** The first chunk is one frame with two frames of right context (`--tts-frames
   1,4,8,2`, the new default) instead of two frames and four: the samples of the first two frames come
   out identical, first sound 158 -> 102 ms. The recorded graph is kept across seeds (it used to be
   recorded again for every request seed) and the server runs a short request after loading so the first
   real request finds every kernel built and the graph recorded: first request 124 ms, later 105 ms.

## Where a step goes now (Veena int4, nsys, median kernel times, one shared-card profile)

Per layer: gate+up 39 us (26.6 MB, 72 % of the bandwidth), qkv 17 us, o and down 14.5 us each on
average (o 5 MB, down 13.4 MB), attention 8.7 us. Per step: 28 layers about 2.63 ms, head 102 us (int8,
88 MB), token choice 33 us, embedding 1.5 us: 2.77 ms of kernels against 3.02 ms per token measured, the
difference being the gaps between the 144 recorded kernels and the host round trip. The weights read
per token are 1.64 GB; at the card's 936 GB/s the floor is 1.8 ms, so the step runs at about 60 % of it.
SNAC is about 4 % of a clip (33 ms of 785), so moving it to a second stream could gain at most that.

## Accuracy

**Veena: int4 is fine. Svara: plain int4 is not; use int8, or int4e which is close but not proven equal.**

Veena, 10 sentences (5 Hindi, 5 English), 3 sampling seeds, whisper-small as the judge, word error rate
with per-sentence errors capped at the reference length (the judge sometimes loops):

| Weights | Hindi | English | All |
|---|---|---|---|
| bf16 | 29.4 % (74/252) | 1.7 % (3/174) | 18.1 % |
| int8 | 31.7 % (80/252) | 0.0 % (0/174) | 18.8 % |
| int4 | 27.4 % (69/252) | 1.1 % (2/174) | 16.7 % |
| int4, first chunk 1+2 frames | 28.6 % (72/252) | 1.1 % (2/174) | 17.4 % |

The judge is weak on Hindi (even bf16 is near 30 %), so only the differences between rows mean
anything, and a single seed moves a row by several points; over three seeds int4 is not worse than bf16
or int8. Audio level: mean RMS 0.076 (bf16), 0.078 (int8), 0.087 (int4), peaks 0.4-0.75 in all; the share
of energy by band is the same within 1 point.

Svara, 5 Hindi sentences, 2 seeds, same judge and cap (10 clips per row, so a row moves by several
points between seeds):

| Weights | Hindi |
|---|---|
| int8 | 28.0 % (47/168) |
| int4 | 53.0 % (89/168), clips run long and open with a spurious word |
| int4e | 32.7 % (55/168) |

Against the same model in bfloat16 the logits at six points of a generated sequence are off by a
relative L2 of 1.3e-2 (int8), 1.0e-1 to 1.1e-1 (int4) and 6.5e-2 to 7.4e-2 (int4e); keeping only the
down projections in int8 gave 8.5e-2. Refitting the group scales by least squares after the clipping
search changed little (1.13e-1 -> 1.02e-1 without the edge layers). `tests/tts_llm_quant_probe.rs` prints
this comparison. int4e is therefore the nearest to int8 that stays near 3.7x, but its Hindi error is still
4.7 points above int8's on this small set; a calibrated quantiser (GPTQ style) is the next thing to try.

Language-model golden test (`tts_llm_golden`, relative L2 of the logits of the last prompt position
over the 28,681 audio rows, argmax always the reference's token 128983):

| Weights | before this work | after |
|---|---|---|
| bf16 | 4.6e-3, greedy tokens match for 41 steps | 4.1e-3, 40 steps |
| int8 | 6.2e-3, 12 steps | 8.6e-3, 12 steps |
| int4 | n/a | 7.6e-2, 3 steps |

The greedy sequence diverges from the reference after 40 tokens in bf16 because the two
implementations sum in different orders and the bfloat16 roundings flip at near-ties; the logits stay
within 0.125. int4 has a clearly larger logit error and its greedy sequence diverges at once, but the
audio is not worse by the judge above. The SNAC golden test is unchanged (relative L2 2.1e-6).

## What did not pay

* **Self-drafting from the model's own early layers.** `tests/tts_llm_exit_probe.rs` takes the best token
  after the first N layers (final norm, the real head) and compares it with the whole model's best
  token over 150 greedy steps: 0 % at 4, 8 and 12 of 28 layers, 0.7 % at 16 and 20, 4.7 % at 24. A draft
  of 24 layers costs 86 % of a step, so there is no speed-up to be had from verifying several
  positions at once. A trained draft head or a small separate draft model would be needed.
  Drafting from the generated codes (n-gram) was not tried: the four codebooks of 4096 codes make exact
  repeats of a seven-token frame unlikely.
* **Four weight requests per lane** (instead of two) was slower (gate+up 45.5 against 39.4 us, register
  pressure); **16 warps per block** and **4 warps per block** were within noise of 8.
* **A second stream for SNAC**: at 4 % of the clip it cannot give more than 4 %.

## Not done

* Prompt chunks still use scalar FMAs (8 tokens per pass over the weights); a tensor-core product would
  bring Svara's 35 ms prefill under 30 ms. Veena's is 23 ms.
* The per-token host round trip (graph launch, stream sync, 4-byte read) is still there: about 0.2 ms of
  the 0.25 ms difference between kernel time and step time; two steps in flight with the token written
  to mapped host memory would remove most of it.
* The SNAC kernels were not tuned (4 % of a clip).

## How to reproduce

`OJAS_TTS_REPEAT=7 ojas tts-llm <model dir> "<text>" --snac <snac dir> --voice kavya --tts-quant int4
--tts-max-tokens 260` prints the warm median. `OJAS_TTS_CANCEL_AT_MS=n` times a stop (it lands within
about a millisecond). `ojas serve <model dir> --snac <snac dir> --tts-quant int4` serves
`/v1/audio/speech` with the first chunk after one frame.
