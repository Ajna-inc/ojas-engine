# Kokoro-82M text to speech

`ojas tts <model dir> <text> [--tts-device cpu|cuda]` writes a 24 kHz WAV. The host path
(`crates/ojas-cpu/src/cpu_tts.rs`) is the oracle; the card path (`crates/ojas-cuda/src/tts.rs`,
`tts_kernels.rs`) runs the same network. Warm timing: `OJAS_TTS_REPEAT=n ojas tts ...` prints the
median of n passes and the real-time factor (seconds of audio per wall second).

## Speed (warm median, real-time factor)

Texts: short 6.2 s of audio, medium 24.2 s, long 63.9 s (three pieces). Reference: the reference framework
Kokoro package on the same machine (RTX 3090 Ti, Ryzen 9 7900X), same phonemes.

| device | text | Ojas | reference | ratio |
|---|---|---|---|---|
| card | short | 509x | 140x | 3.6x |
| card | medium | 629x | 185x | 3.4x |
| card | long | 622x | 183x (one 27 s piece) | 3.4x |
| host | short | 11.2x | 10.7x | 1.05x |
| host | medium | 11.0x | 4.8x | 2.3x |

Card numbers were taken with no other job on the card. Host numbers move with other load on the
machine (a busy machine gave 8x to 10x); the host figures above are the best of several runs at a
load average under 5.

Memory: card path about 1.1 to 1.4 GB of video memory and 1.1 GB resident; host path 0.64 GB
(short) to 1.4 GB (medium) resident. the reference framework: 1.1 GB video memory and 1.8 GB resident on the card,
2.9 GB resident on the host.

## What makes it fast

Card: every convolution and every matrix product of the encoder, the prosody stack and the recurrent
inputs is one implicit product on the tensor cores (`tts_cv*` tiles of 64 x 64 to 128 x 128 over 2 to 8
warps, 3 or 4 stages of 16-byte `cp.async` into 64-byte rows swizzled by chunk, `ldmatrix`, m16n8k16
steps). The input is channel-last f16 with a zero border (one pass that applies the style norm's scale and
shift and the Snake or leaky activation while it transposes), the weights are f16 rows with the taps
outermost, prepared at load; the tile and the split of K come from a fitted cost rule (`vae::cv_search`).
The epilogue goes through shared memory and writes the f32 output in rows with bias, residual, scale and
accumulate, and adds the per-channel sums of the values and of their squares (f64) that the next instance
norm needs, so no statistics pass reads the output again. Products of 128 inputs are added in f16 before
they join the f32 sums in the convolutions of 256 inputs or more (`OJAS_TTS_HSUM=off` keeps f32 sums
throughout; the stage errors below are with them on). The dense layers carry every operand as a high and a
low f16 part (`[hi|lo|hi]` against `[hi|hi|lo]`, one product of 3k inputs, about 20 bits of each factor).
The recurrence runs on 64 blocks that pass the hidden state as 64-bit words carrying the step number, so a
step costs one write and one read of the level-2 cache. Freed buffers stay in the stream-ordered pool (the
default hands them back at every synchronisation and the next pass maps them again, about 10 ms of a
24 s pass).

Host: register-tiled AVX2 products for the convolutions (the padded input rows are the right
operand), the transposed convolutions (a product followed by an overlap-add) and the dense
layers; the Snake activation with a vector sine; norm, activation and padding in one pass; the
STFT and inverse STFT driven by tables of the trigonometric values and run on the worker pool;
the recurrence's matrix-vector products vectorised; freed tensors stay in the process heap.

`OJAS_TTS_SUMS=f32` runs the card path with the original f32 kernels; `OJAS_TTS_SUMS=f16` keeps
the tensor-core convolutions but drops the split of the dense layers (the encoder then misses the bound);
`OJAS_TTS_CV=off` returns the convolutions to the previous 128 x 64 kernel, `OJAS_TTS_CV=split` sends every
product through the parts of a split K.

## Accuracy

Stage errors are relative L2 against the reference on the golden file (bound 2e-3 on the card):

| stage | f32 kernels | tensor cores |
|---|---|---|
| encoder | 3e-6 | 4.5e-6 (split), 2.3e-3 (single f16 pass, over the bound) |
| duration | 1e-6 | 1.0e-6 |
| F0, N | 5e-7, 3e-7 | 4.0e-5, 5.1e-5 |
| decoder encode, decode | 1e-6 | 3.7e-4, 3.7e-4 |
| audio against the reference | 9e-2 | 1.45e-1 (bound 0.3) |

The audio figure is a waveform comparison of a vocoder whose harmonics depend on phase, so small
differences in pitch accumulate into it; it is not a perceptual measure. Word error rate of the
three texts read back by Ojas's own speech model (whisper-small, CPU), against the input text:

| text | f32 kernels | tensor cores | host |
|---|---|---|---|
| short (19 words) | 0.0% | 0.0% | 0.0% |
| medium (78 words) | 2.6% | 0.0% | 2.6% |
| long (209 words) | 0.0% | 0.0% | 0.0% |

## Where the time is (card, 24 s text, about 38 ms)

Kernel time of a pass is about 37 ms with the card to ourselves: about 17 ms in the convolutions (the
128-channel ones at the generator's full length run at 55 to 60 TFLOPS against about 80 for the card's
f16 products with f32 sums, measured with a loop of `mma.sync` alone: `examples/mma_peak.rs`), 4 ms in the
recurrence, 4 ms preparing the next convolution's input, 5 ms in the dense layers and attention, the rest
small kernels. The duration read-back splits the pass in two (the first part, encoder and duration, is
about 8 ms). `examples/tts_conv_bench.rs` times every distinct convolution of a pass on its own and prints
the rate and the share of the peak. Cold start with an empty kernel cache is about 8 s.
