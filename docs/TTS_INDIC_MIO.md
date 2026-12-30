# Indic-Mio text to speech

`ojas tts-llm` and `ojas serve` speak with Indic-Mio straight from its published folder: the bf16 safetensors are read as they
are (quantised while loading if asked) and the MioCodec decoder reads its own safetensors. There is no conversion step.

Licences: the language model is Apache-2.0 (a fine-tune of an Apache-2.0 model); the codec (MioCodec) is MIT; the four preset
voices come from a MIT repository. Everything specific to the model is in `crates/ojas-cli/src/tts_mio.rs`, the `qk_norm` branches of
`crates/ojas-cuda/src/tts_llm.rs`, `tts_mio_kernels.rs`, `crates/ojas-{cpu,cuda}/src/miocodec*.rs`, and the checkpoint's `config.json`.

## The model

* Language model: Qwen3 blocks (hidden 1024, 28 layers, 16 query and 8 key/value heads of 128, MLP 3072, tied embeddings,
  vocabulary 164480, rope theta 1e6). Queries and keys get a per-head RMS norm before the rotation; the query width (2048)
  differs from the hidden width. The head keeps the 12824 rows from the end token (151645) to the last audio code; ids between
  the end token and the first code (151669) are masked. The prompt is the chat template: `<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n`.
  Sampling is the model card's: temperature 0.9, top-p 0.9. Emotion tags (`<happy>`) go at the end of the text.
* Speech is one code per 40 ms (25 Hz, 12800 codes: id 151669 + code), so a second of audio is 25 tokens.
* Codec: MioCodec-25Hz-24kHz. The five-level FSQ code is projected to 768, a 6-layer windowed transformer, a x2 transposed
  convolution, two ResNet blocks, an 8-layer decoder transformer whose layers are conditioned on a 128-number voice vector
  (adaptive norm), and an ISTFT head (960 samples per code, 24 kHz).
* The model card's samples are 44.1 kHz, made by a finetuned codec and a vocoder. That path is not implemented: the 24 kHz codec is used.

## How it runs

* Weights bf16, int8 or int4 (`--tts-quant bf16|int8|int4|int4e`), layouts and tensor-core kernels of the other audio-token
  models. All matrices satisfy the divisibility rules (hidden 1024 and 3072, 2048 for the output projection).
* The step is recorded as a graph; sampling and the id mask run on the card: one replay and a four-byte read per token.
* Codes are decoded in pieces (first 4 codes, then 12; 48 codes of left and 24 of right context; 8 on the right for the first piece) and
  the pieces are joined with a 10 ms raised-cosine mix. Cancelling is read before every token.
* The reference decoder normalises with statistics of the whole utterance (group norm), so the statistics decide the level and
  the spectrum of the result. Three ways to get them exist on the card (`GnMode`):
  * a whole utterance decoded once, after the last code, with its own statistics (`Own`): identical to the reference (relative L2 1.3e-4 on
    19 generated code sequences, 16-bit output). This is what a file (`--out`) and a plain `/v1/audio/speech` reply use, since nothing
    is sent before the end;
  * a stream (`--tts-stream`, `"stream": true`): pieces decoded with running statistics: the statistics of the voice (below) count as
    25 codes, and the codes of the pieces decoded so far are added as they arrive (`--tts-gn-prior N` sets the weight);
  * fixed numbers pooled over 27 utterances (`crates/ojas-cpu/src/miocodec_gn.txt`), kept for the host decoder and the goldens.
* The norms after the voice-conditioned layers see activations that depend on the voice, so the pooled numbers were the cause of the
  level gap (+2.4 dB, band energies off by up to 6 dB). Setting a voice therefore decodes a short primer of spoken sentences
  (`miocodec_prime.txt`, 1056 codes in seven languages, about 15 ms) as one utterance and keeps the statistics it gives for that voice.
* Voices: eight built in (`sample1` to `sample4` from the model card's samples, `en_female`, `en_male`, `jp_female`,
  `jp_male`; the default is `sample1`) in `miocodec_voices.json`, or `--voice FILE` with 128 numbers. A voice for a new
  reference clip is made offline with `tools/indic_mio/make_voice.py` (WavLM-base+ through the codec's encoder); the engine has no encoder.

## Use

```
ojas tts-llm <indic-mio dir> 'नमस्ते, आप कैसे हैं?' --voice sample1 --out x.wav [--tts-quant bf16|int8|int4] [--tts-seed N]
   [--tts-frames first,chunk,left,right[,first_right]] [--tts-max-tokens N] [--snac <codec dir>]
ojas serve <indic-mio dir> --port 8420      POST /v1/audio/speech {"input": ..., "voice": "sample1", "stream": true}
```

The codec folder is `<dir>/codec`, else `codecs/miocodec-25hz-24khz` beside the model collection (one or two levels up), else `--snac`.

## Checks

Goldens against the reference framework (CPU float32 reference; the reference library for the language model):

| Part | Result |
|---|---|
| Codec on the host vs reference package, 100 codes | wave relative L2 4.3e-6, max abs 6.7e-6, every stage below 3e-6 |
| Codec on the card vs reference | relative L2 4.2e-6, max abs 5.2e-6 |
| Pieces joined vs the whole (fixed statistics), 8+25 codes, 64 left/32 right | relative L2 0.03; step at the joins 2.0x the local mean step |
| Language model logits on the audio rows, bf16 / int8 / int4 / int4e | mean relative L2 4.8e-3 / 8.3e-3 / 0.15 / 0.041; top-1 equal 114, 113, 98, 100 of 128 |
| Prompt ids vs the model's tokenizer | equal on ten texts (Hindi, English, Tamil, Bengali, tags) |

Greedy tokens differ often from the reference because audio-code distributions have many near ties (the biggest gap at a differing top-1 is
0.5 logit for bf16, int8 and int4e, 0.75 for int4).

### Level and spectrum: the cause

The same 19 code sequences (six languages, voice `sample1`) decoded three ways against the reference package
(`tools/indic_mio/decode_codes.py`, `compare_decodes.py`, example `mio_decode`):

| decode | level vs reference | band energies vs reference (mean, worst clip) | waveform |
|---|---|---|---|
| card, whole utterance, own statistics | 0.00 dB | 0.00 dB | relative L2 1.3e-4 |
| card, pooled fixed statistics (before) | +2.44 dB (clips +0.41 to +3.64) | -2.3 dB in the top band, worst 6.3 dB | phase differs |
| card, statistics primed on the voice | -0.10 dB (-1.72 to +1.10) | worst 4.7 dB on one clip | phase differs |
| card, streamed, running statistics | -0.45 dB (-1.69 to +0.60) | worst 3.4 dB on one clip | phase differs |

So the gap was only the statistics. Whole-utterance decoding is bit-close to the reference.

### Token choice

The on-card choice kept the eight best ids of each 256-id slice of the head and sorted that short list. The first token of a short Marathi word is
flat over thousands of ids (the largest has 0.7 % of the mass), so the nucleus was cut. A kernel that takes temperature, top-k, nucleus and the
draw over every id is used for this model (chi-square of the first-token histogram against the model library's sampler over 2000 draws:
800 on 90 degrees of freedom before, 124 after). Settings are the card's: temperature 0.9, top-p 0.9, no repetition penalty, no top-k
(`--tts-top-k 50` is available: the card's library version applies it silently; both pass the same). Counts of generated codes
agree with the reference on 8 texts and 30 to 60 seeds each (longest texts: mean 131.8 vs 131.6, 157.6 vs 158.2, 99.9 vs 98.2); the shortest Marathi word
is 23 codes against 20 (t = 2.2). Runaway generations (limit 1024 codes) occur in both at a few per cent on one Hindi text.

### Quality gate

`tools/speech_quality.sh --model indic-mio` (Whisper large-v3-turbo on the engine as the judge; 3 seeds, 135 clips a setting; the reference is
transformers bf16 with the codec's own statistics, 4 seeds; the aligned mel distance is not-a-number for clips whose lengths differ by more than a factor of two, where it used to be 1e9).
Whole-utterance path, level difference to the reference (dB) / worst band difference (dB) / word or character error rate (reference in the first column):

| lang | ref err | bf16 | int8 | int4 | int4e |
|---|---|---|---|---|---|
| en | 5.9 | -0.08 / 0.34 / 6.5 | -0.08 / 0.10 / 6.0 | -0.10 / 0.45 / 6.2 | -0.03 / 0.17 / 6.9 |
| hi | 10.5 | +0.59 / 0.11 / 4.5 | +0.52 / 0.11 / 7.3 | +0.72 / 0.48 / 4.7 | +0.61 / 0.25 / 4.9 |
| hinglish | 70.5 | +0.12 / 0.16 / 78.7 | -0.08 / 0.31 / 67.3 | +0.06 / 0.14 / 69.5 | -0.03 / 0.18 / 66.9 |
| mr | 27.1 | +0.39 / 0.41 / 28.3 | +0.55 / 0.51 / 26.7 | +0.10 / 0.22 / 31.1 | +0.37 / 0.12 / 27.8 |
| bn | 14.5 | +0.01 / 0.57 / 12.3 | +0.09 / 0.40 / 15.8 | +0.26 / 0.26 / 13.5 | +0.21 / 0.44 / 12.9 |
| ta | 8.6 | -0.21 / 0.94 / 11.8 | -0.33 / 0.54 / 6.1 | -0.43 / 0.34 / 11.0 | -0.68 / 0.52 / 6.6 |
| te | 28.0 | +0.79 / 0.47 / 18.6 | +0.50 / 0.29 / 14.7 | +0.87 / 0.42 / 19.2 | +0.60 / 0.23 / 19.8 |

Before: every format +2 to +3.5 dB and band errors up to 4 dB in every group. Now level and band energy are inside the 1 dB limit in every group and
format, intelligibility is at the reference's level in all of them (int4 and int4e included), and clicks, clipping, DC and f0 statistics pass.
The streamed path (bf16, `--tts-stream`) has the same error rates; its levels are -0.74 to +0.47 dB and the worst band difference is 0.98 dB, except
two groups of nine clips (mr 1.57 dB, te 1.53 dB).

The gate as a whole still reports failures, and so does the reference pipeline: drawn with other seeds (11 to 13) and put through the same
comparison, transformers bf16 fails five of seven groups (repeat score in bn, en, hi, mr, ta; duration in en; bad clips in ta; an inner gap of 15 s in hi).
What remains for the engine in each run (which groups move with the draw) is the same kind: the repeat score and the largest gap, lead and tail
are maxima over nine to thirty-nine clips, and one runaway or hallucinated clip in a group decides them; the mel distance and the
bad-clip fraction in the one-word clips (`ta01`, `te01`, `mr01`: one second of speech, Whisper often hears another word) move
the same way. The limits (three standard deviations of two reference draws) are too tight for these. The repeat score above the limit in
whole-utterance bf16: bn, mr, ta; int8: bn, mr, ta; int4 and int4e: bn, en, mr, ta or hinglish (a different set with other seeds).
Baseline of the shipped format (bf16): `docs/speech_quality_baseline.json`.

## Speed

Same card, same text (Hindi, 188 tokens, 7.5 s of audio), warm medians of 6; the transformers run is the model card's code (`generate` in bf16, then the codec, not streaming).
The card was shared with other jobs at times, so the figures are labelled shared-card.

| | tokens/s | real time | first audio | prefill | card memory |
|---|---|---|---|---|---|
| engine bf16, streamed (before) | 358 | 14.3x | 63 ms | 21 ms | 1.6 GB |
| engine int8, streamed (before) | 399 | 15.9x | 69 ms | 28 ms | 1.2 GB |
| engine int4, streamed (before) | 472 | 18.8x | 37 ms | 9 ms | 0.97 GB |
| engine bf16, whole utterance (quiet card) | 552 | 21.9x | = total | 12 ms | 1.6 GB |
| engine int8, whole utterance (quiet card) | 642 | 25.4x | = total | | 1.2 GB |
| engine bf16, streamed (quiet card, 4.3 s Hindi) | 373 | 14.8x | 54 ms | 12 ms | 1.6 GB |
| transformers bf16 | 76 | 3.0x | 2.3 s (whole clip) | | 2.2 GB peak |

Cold start from the disk after evicting the page cache: 11 s load, 0.7 s for the clip, first audio 235 ms (bf16) and 242 ms (int8); warm start 1.0 s load.
Targets: 4x real time on bf16 (14x), first audio under 150 ms (63 ms warm; 235 ms on the first call after a cold load), under 2 GB int8 (1.2 GB).

## Server

`ojas serve <indic-mio dir>` (the folder was not recognised before) answers `POST /v1/audio/speech` (wav, pcm; `stream: true` for chunks),
`GET /v1/audio/voices`, `/health`, `/ready`, `/v1/models`, `/props`. A whole reply is decoded with the utterance's own statistics, a streamed one
with running statistics. A voice that is not built in is a 400 (a request cannot read a voice file), as are an empty input, bad JSON and a format other than wav or pcm.
Quiet card, a 5.08 s Hindi sentence: whole reply 0.23 s (22x); streamed first byte 53 ms, 0.346 s in all; five repeats within 1 ms.
A client that disconnects mid-stream: the next request is served at once (first byte 127 ms on a card shared with two other jobs);
eight sequential requests (both modes, four voices) all answered. Stop latency from the command line (`OJAS_TTS_CANCEL_AT_MS`): 0.3 to 4.7 ms
after the flag is raised during generation (shared card); a stop raised during the prefill waits for it (about 100 to 250 ms for a 450-character prompt on a shared card).

## Not covered

Voices from arbitrary reference clips at run time (needs the WavLM encoder); the 44.1 kHz codec and vocoder; a language-specific text normaliser.
