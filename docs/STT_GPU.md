# Speech to text on the card

Whisper (tested with `openai/whisper-large-v3-turbo` and `whisper-small`) runs end to end on a
CUDA card: the log-mel frontend, the two-convolution stem, the encoder, the decoder with its
key/value caches and cross-attention, the logits and the greedy choice. The host does no model
math. `ojas serve <whisper.gguf>` uses the card by default (banner: `speech model | cuda`);
`--device cpu` keeps the CPU model, which is also the oracle in the tests.

## What runs where

| stage | before | now |
|---|---|---|
| log-mel (400-point DFT, 128 slaney mels) | CPU | card, matches the Hugging Face extractor to 3.5e-5 |
| conv stem + positions | CPU | card (f16 tensor-core matmuls) |
| encoder, 32 blocks | card (tanh GELU, f16 split) | card, int8 matmuls (default) or f16 (`OJAS_STT_F16=1`), exact GELU, recorded as one graph |
| decoder step | CPU | card, one recorded graph per 4 tokens |
| cross keys/values | CPU | card, once per window |
| logits, argmax, stop check | CPU | card (`wh_pick`); the host reads 4 picks at a time |
| timestamps, temperature fallback, suppress lists | CPU | host rules over card logits (one logits row per step) |

The segment rules live in `ojas-cpu/src/whisper_decode.rs` behind a `SpeechModel` trait, so the
same code drives the CPU model and `CudaWhisper`.

## Numbers

Card: RTX 3090 Ti, shared with other jobs. Every figure is a warm median or minimum of 7 to 9
runs and was taken with the card at 0 to 2 percent utilisation before the run, unless noted.
The reference is the `transformers` Whisper pipeline in fp16 with sdpa attention on the same card,
greedy, same clip, same language.

| clip | reference | this path | ratio | reference CPU time | this path CPU time |
|---|---|---|---|---|---|
| 3.0 s | 75 ms | 41 ms | 1.8x | 162 ms | about 0 ms |
| 3.0 s, phone quality | 75 ms | 41 ms | 1.8x | 150 ms | about 0 ms |
| 3.7 s | 87 ms | 45 ms | 1.9x | 169 ms | about 0 ms |
| 6.2 s | 111 ms | 51 ms | 2.2x | 289 ms | about 0 ms |
| 10 s | 118 ms | 57 ms | 2.1x | 196 ms | about 0 ms |
| 30 s window | 257 ms | 116 ms | 2.2x | 323 ms | about 2 ms |
| 5 minutes | 3480 ms | 1185 ms | 2.9x | 7345 ms | 63 ms |

A third-party int8 float16 runtime measured the same way took 98 to 220 ms per clip and 720 to 1150 ms of CPU time.

Time in this path: the encoder is 29 ms of every clip (a 30 s window is always encoded), the
decoder costs 0.9 ms per token. The first token is ready 0.9 ms after the encoder.
Streaming (`Utterance::push`) feeds mel frames as audio arrives; because the encoder dominates,
the time from the end of speech to the text is about the same as the batch time.

Memory (turbo): 1.1 GB of weights, caches and workspace with int8 encoder matmuls
(`vram_bytes`); the reference peaks at 1.68 GB. Host RSS 750 MB of the example while the model file
is read.

The CPU wait uses the driver's blocking synchronisation, so a thread sleeps while the card
works. With `OJAS_STT_SPIN=1` it spins and CPU time rises to 70 to 160 ms per run.

## Accuracy

* Mel against the Hugging Face feature extractor: max abs diff 3.5e-5.
* Tokens equal to the CPU model (f32 weights) on whisper-small 8 of 8 clips and on the turbo
  model on the clips listed in the notes.
* Words against the reference on 33 clips (clean and phone quality, English and Hindi): 0.00 percent
  WER, 33 of 33 identical, with the int8 encoder and with f16.
* Exact (erf) GELU matters: the tanh form changed two words in 33 clips.
* A shortened encoder window (`OJAS_STT_CONTEXT`, seconds per step) makes the model loop and
  repeat on phone clips (WER 145 to 425 percent), so the full 30 s window is the default.

## Switches

`OJAS_STT_F16=1` f16 encoder matmuls. `OJAS_STT_SPIN=1` spinning wait. `OJAS_STT_HOST_GREEDY=1`
picks on the host. `OJAS_STT_TRACE=1` per-stage timings. `OJAS_STT_CONTEXT=s` shortened window
(not recommended). `OJAS_CUDA_PROFILE=1` per-kernel table.

## Not done

Batched decoding of fallback candidates, int8 decoder weights, and a shorter encoder window that keeps accuracy.
The encoder at 29 ms is bound by the int8 matmuls and the attention (about 9 ms); short clips
cannot go lower without a smaller window.
