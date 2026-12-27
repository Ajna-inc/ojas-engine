# Indic-Mio text to speech

`ojas tts-llm` and `ojas serve` speak with Indic-Mio straight from its Hugging Face folder: the bf16 safetensors are read as they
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
* The reference decoder normalises with statistics of the whole utterance (group norm), so a piece decoded alone is a different
  rendering of the phase. Streaming uses fixed statistics pooled over 27 utterances (6 languages, 8 voices) in
  `crates/ojas-cpu/src/miocodec_gn.txt`. Whole-utterance decoding with the utterance's own statistics (`Norm::Own`) is kept for the goldens.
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

Goldens against PyTorch (CPU float32 reference; transformers for the language model):

| Part | Result |
|---|---|
| Codec on the host vs reference package, 100 codes | wave relative L2 4.3e-6, max abs 6.7e-6, every stage below 3e-6 |
| Codec on the card vs reference | relative L2 4.2e-6, max abs 5.2e-6 |
| Pieces joined vs the whole (fixed statistics), 8+25 codes, 64 left/32 right | relative L2 0.03; step at the joins 2.0x the local mean step |
| Language model logits on the audio rows, bf16 / int8 / int4 / int4e | mean relative L2 4.8e-3 / 8.3e-3 / 0.15 / 0.041; top-1 equal 114, 113, 98, 100 of 128 |
| Prompt ids vs the model's tokenizer | equal on ten texts (Hindi, English, Tamil, Bengali, tags) |

Greedy tokens differ often from the reference because audio-code distributions have many near ties (the biggest gap at a differing top-1 is
0.5 logit for bf16, int8 and int4e, 0.75 for int4).

Quality gate (`tools/speech_quality.sh --model indic-mio`; Whisper large-v3-turbo on the engine as the judge; 3 seeds, 145 clips a setting; the reference is
transformers bf16 with the codec's own statistics, 4 seeds). Word or character error rate against the text, engine vs reference:

| lang | ref | bf16 | int8 | int4 | int4e |
|---|---|---|---|---|---|
| en | 5.9 | 4.4 | 6.5 | 6.3 | 6.7 |
| hi | 10.5 | 8.2 | 9.3 | 8.8 | 7.6 |
| hinglish | 70.5 | 66.7 | 70.3 | 70.5 | 64.5 |
| mr | 27.1 | 27.2 | 28.9 | 21.7 | 21.7 |
| bn | 14.5 | 20.5 | 14.0 | 14.6 | 12.3 |
| ta | 8.6 | 6.6 | 4.4 | 5.7 | 9.2 |
| te | 28.0 | 18.1 | 23.7 | 26.0 | 10.7 |

Intelligibility is at the reference's level in every language and format, int4 included. The gate as a whole FAILS for every format,
all on signal level and shape: the engine's clips are 2 to 3.5 dB louder than the reference and the band energies differ by up to 4 dB
(the limits are 1 dB), which comes from decoding with fixed instead of per-utterance group-norm statistics. The mel distance, the
repeat score and a few durations also exceed the limits in some groups (int4 and int4e more often); some mel values are huge in the
reference itself (a degenerate clip), so that metric is not usable as is for this model. The model is therefore not in the shipped baseline.

## Speed

Same card, same text (Hindi, 188 tokens, 7.5 s of audio), warm medians of 6; the transformers run is the model card's code (`generate` in bf16, then the codec, not streaming).
The card was shared with other jobs at times, so the figures are labelled shared-card.

| | tokens/s | real time | first audio | prefill | card memory |
|---|---|---|---|---|---|
| engine bf16 | 358 | 14.3x | 63 ms | 21 ms | 1.6 GB |
| engine int8 | 399 | 15.9x | 69 ms | 28 ms | 1.2 GB |
| engine int4 | 472 | 18.8x | 37 ms | 9 ms | 0.97 GB |
| transformers bf16 | 76 | 3.0x | 2.3 s (whole clip) | | 2.2 GB peak |

Cold start from the disk after evicting the page cache: 11 s load, 0.7 s for the clip, first audio 235 ms (bf16) and 242 ms (int8); warm start 1.0 s load.
Targets: 4x real time on bf16 (14x), first audio under 150 ms (63 ms warm; 235 ms on the first call after a cold load), under 2 GB int8 (1.2 GB).

## Not covered

Voices from arbitrary reference clips at run time (needs the WavLM encoder); the 44.1 kHz codec and vocoder; a language-specific text normaliser.
