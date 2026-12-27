# Kokoro-82M text to speech

`ojas tts <model dir> <text> [--tts-device cpu|cuda]` writes a 24 kHz WAV. The host path
(`crates/ojas-cpu/src/cpu_tts.rs`) is the oracle; the card path (`crates/ojas-cuda/src/tts.rs`,
`tts_kernels.rs`) runs the same network. Warm timing: `OJAS_TTS_REPEAT=n ojas tts ...` prints the
median of n passes and the real-time factor (seconds of audio per wall second).

## Speed (warm median, real-time factor)

Texts: short 6.2 s of audio, medium 24.2 s, long 63.9 s (three pieces). Reference: the PyTorch
Kokoro package on the same machine (RTX 3090 Ti, Ryzen 9 7900X), same phonemes.

| device | text | Ojas | PyTorch | ratio |
|---|---|---|---|---|
| card | short | 278x | 141x | 2.0x |
| card | medium | 358x | 186x | 1.9x |
| card | long | 353x | 184x (one 27 s piece) | 1.9x |
| host | short | 11.2x | 10.7x | 1.05x |
| host | medium | 11.0x | 4.8x | 2.3x |

Card numbers were taken with no other job on the card. Host numbers move with other load on the
machine (a busy machine gave 8x to 10x); the host figures above are the best of several runs at a
load average under 5.

Memory: card path about 1.1 to 1.4 GB of video memory and 1.1 GB resident; host path 0.64 GB
(short) to 1.4 GB (medium) resident. PyTorch: 1.1 GB video memory and 1.8 GB resident on the card,
2.9 GB resident on the host.

## What makes it fast

Card: convolutions are implicit products on the tensor cores (f16 operands, f32 sums) with a
128 x 64 tile, f16 weights prepared at load, the next slab's loads in flight and the input offsets
in a table; the instance-norm statistics and the f16 preparation of the next convolution's input
are one kernel; the dense layers and the attention (scores, softmax, context) are batched tensor
products in which every operand is carried as a high and a low f16 part (three passes), which
keeps the encoder at 2e-5 against the reference; the recurrence runs on 64 blocks that meet at a
counter after every step instead of two blocks.

Host: register-tiled AVX2 products for the convolutions (the padded input rows are the right
operand), the transposed convolutions (a product followed by an overlap-add) and the dense
layers; the Snake activation with a vector sine; norm, activation and padding in one pass; the
STFT and inverse STFT driven by tables of the trigonometric values and run on the worker pool;
the recurrence's matrix-vector products vectorised; freed tensors stay in the process heap.

`OJAS_TTS_SUMS=f32` runs the card path with the original f32 kernels; `OJAS_TTS_SUMS=f16` keeps
the tensor-core convolutions but drops the three-pass split of the dense layers.

## Accuracy

Stage errors are relative L2 against the reference on the golden file (bound 2e-3 on the card):

| stage | f32 kernels | tensor cores |
|---|---|---|
| encoder | 3e-6 | 1.8e-5 (split), 2.3e-3 (single f16 pass, over the bound) |
| duration | 1e-6 | 3.7e-6 |
| F0, N | 4e-5, 5e-5 | 4e-5, 5e-5 |
| decoder encode, decode | 3.7e-4 | 3.8e-4 |
| audio against the reference | 9e-2 | 1.5e-1 (bound 0.3) |

The audio figure is a waveform comparison of a vocoder whose harmonics depend on phase, so small
differences in pitch accumulate into it; it is not a perceptual measure. Word error rate of the
three texts read back by Ojas's own speech model (whisper-small, CPU), against the input text:

| text | f32 kernels | tensor cores | host |
|---|---|---|---|
| short (19 words) | 0.0% | 0.0% | 0.0% |
| medium (78 words) | 2.6% | 0.0% | 2.6% |
| long (209 words) | 0.0% | 0.0% | 0.0% |

## Where the time is (card, 24 s text, about 68 ms)

About 31 ms convolutions (the large ones run at roughly 45 TFLOPS, about half of the card's
f16-with-f32-sums peak), 9 ms dense layers and attention, 8 ms statistics and preparation, 5 ms
recurrence, the rest small kernels. The duration read-back splits the pass in two; the first part
(encoder and duration) is about 12 ms and is limited by the GPU, not the launches.
