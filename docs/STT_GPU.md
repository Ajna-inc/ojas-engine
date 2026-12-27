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
| 3.0 s | 74 ms | 24.2 ms | 3.1x | 135 ms | about 1 ms |
| 3.0 s, phone quality | 70 ms | 24.2 ms | 2.9x | 132 ms | about 1 ms |
| 6.2 s | 91 ms | 28.4 ms | 3.2x | 154 ms | about 0 ms |
| 10 s | 110 ms | 32.0 ms | 3.4x | 169 ms | about 1 ms |
| 30 s window | 242 ms | 59.3 ms | 4.1x | 304 ms | about 1 ms |
| 5 minutes | 2479 ms | 599 ms | 4.1x | 3127 ms | 14 ms |

This path: fastest of 11 runs (9 for 5 minutes); the reference: median of 7 runs. Card at 0 percent
utilisation before each run.

A third-party int8 float16 runtime measured the same way took 98 to 220 ms per clip and 720 to 1150 ms of CPU time.

Time in this path for a clip of 3 s: the encoder is 19 ms (a 30 s window is always encoded), the
prompt of four tokens one pass of 0.5 ms, then 0.4 ms per token. Encoder per window, by kernel
(RTX 3090 Ti, kernel time in a recorded pass, `nsys stats -r cuda_gpu_kern_sum`):

| kernel (32 blocks) | per block | per window | rate |
|---|---|---|---|
| 8-bit up, 1500x1280x5120 with GELU | 113 us | 3.6 ms | 175 TOPS (55 percent of the card's dense 8-bit peak) |
| 8-bit qkv, 1500x1280x3840 | 87 us | 2.8 ms | 170 TOPS |
| 8-bit out and down (1280 wide), 96-row tiles | 127 us together | 4.1 ms | 190 TOPS |
| attention, 1500 keys, 20 heads of 64 | 144 us | 4.6 ms | 80 TFLOPS counted as 4 N^2 d, f16 sums for P V |
| LayerNorm + residual + 8-bit rows | 31 us | 2.0 ms | memory bound |
| 8-bit rows of the up output | 37 us | 1.2 ms | memory bound |
| 8-bit rows of the attention output | 12 us | 0.4 ms | memory bound |
| cross keys and values of 4 decoder layers (8-bit) | | 0.3 ms | |
| mel, stem, positions | | 0.7 ms | |

The launch gaps are 0.7 ms of a 3 s request (graph start, the host reads of the picks).
Streaming (`Utterance::push`) feeds mel frames as audio arrives; because the encoder dominates,
the time from the end of speech to the text is about the same as the batch time.

Memory (turbo): 1.1 GB of weights, caches and workspace with int8 encoder matmuls
(`vram_bytes`); the reference peaks at 1.68 GB. Host RSS 750 MB of the example while the model file
is read.

The CPU wait uses the driver's blocking synchronisation, so a thread sleeps while the card
works. With `OJAS_STT_SPIN=1` it spins and CPU time rises to 70 to 160 ms per run.
On the own driver (`OJAS_CUDA_DRIVER=own`) the same switch makes a wait spin 100 us and then nap
20 us at a time (timer slack 2 us): the 3 s clip costs 2.7 ms of CPU per request instead of 24.7 ms
(the whole wall time), and takes 24.5 ms against 24.7 ms spinning (card quiet, 15 runs). On a
shared card, 30 s: 8 ms CPU per request.

## Accuracy

* Mel against the Hugging Face feature extractor: max abs diff 3.5e-5.
* Tokens equal to the CPU model (f32 weights) on whisper-small 8 of 8 clips and on the turbo
  model on the clips listed in the notes.
* Words against the reference on 33 clips (clean and phone quality, English and Hindi): 0.00 percent
  WER, 33 of 33 identical, with the int8 encoder and with f16.
* Exact (erf) GELU matters: the tanh form changed two words in 33 clips.
* A shortened encoder window (`OJAS_STT_CONTEXT`, seconds per step) makes the model loop and
  repeat on phone clips (WER 145 to 425 percent), so the full 30 s window is the default.
* A short-clip encoder that keeps the 30 s window's silent keys and values for the rows past the
  audio (`OJAS_STT_PAD=1`) cuts the encoder of a 3 s clip from 19 to 7 ms (the clip to 12 ms), but
  its words differ from the full window on 5 of 33 clips (WER cost 1.7 points, over the 0.5 allowed);
  running the last 8 or 16 layers over the whole window still leaves 2 of the 4 English differences.
  The padded rows of the real window carry what the audio told them, so it stays off.
* On a 5 minute clip (898 words) 4 words differ from the reference, all the spelling of
  "whetstone"; with f16 encoder matmuls none do.

## Switches

`OJAS_STT_F16=1` f16 encoder matmuls. `OJAS_STT_ATT=x1|hh|q2|pv64` other attention sums.
`OJAS_STT_DEC16=1` f16 decoder weights, `OJAS_STT_CROSS16=1` f16 cross keys and values,
`OJAS_STT_NO_PREFILL=1` prompt a token at a time, `OJAS_STT_PAD=1` the short-clip encoder above
(`OJAS_STT_PADLAYERS`, `OJAS_STT_PADLEVEL`). `OJAS_STT_SPIN=1` spinning wait. `OJAS_STT_HOST_GREEDY=1`
picks on the host. `OJAS_STT_TRACE=1` per-stage timings. `OJAS_STT_CONTEXT=s` shortened window
(not recommended). `OJAS_CUDA_PROFILE=1` per-kernel table.

## Not done

Batched decoding of fallback candidates, and a shorter encoder window that keeps accuracy.
What is left of the 3 s clip's 24 ms: encoder 19 ms (8-bit matmuls 10.5 ms at 55 to 60 percent of
the card's 8-bit peak, attention 4.6, memory bound passes 3.6), decoder 5 ms. A 3x lead needs the
matmuls and attention near 80 percent of peak; a shorter window would need an encoder that does
not read the padding rows.
