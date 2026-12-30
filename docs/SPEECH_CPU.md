# Speech on the CPU

Every speech model of the engine runs without a card and without CUDA: `cargo build --release -p ojas-cli` with the default
features links only libc, libm and libgcc.

| Command | Models on the CPU |
|---|---|
| `ojas tts <kokoro dir> --tts-device cpu` | Kokoro |
| `ojas tts-llm <dir> --tts-device cpu` | Veena, Svara-TTS (4-bit weights, SNAC), Indic-Mio (8-bit, MioCodec). Rumik is not on the host yet |
| `ojas transcribe <model> <clip> [--lang xx]` | Whisper (8-bit packed or float GGUF) |
| `ojas serve` | the speech routes, on the CPU when the build has no card path or `--tts-device cpu` is given |

Without `--tts-device` a build with the card path uses the card when one answers, otherwise the CPU.

## How it works

* `ojas_cpu::igemm`: integer panels (16 output rows, 4 inputs per step) read by `vpdpbusd`; 8-bit weights with a scale per
  group, 4-bit weights with a bf16 scale per 64 inputs. One-row products stream the weights through a task queue; larger
  products use register tiles. A blocked float product (`sgemm`) serves convolution stems, the mel transform and codecs.
* `ojas_cpu::tts_lm`: the audio-token language model on the host. `LlmConfig`, `Quant`, `Sampling` and the trait `AudioLm`
  are shared with the card's runner, so the prompt, sampling (repetition penalty, top-k, nucleus, seeded draw) and
  streaming code is one code path. The key and value cache is half precision. Weights come from the checkpoint (quantised at
  load) or from a host pack made by `ojas pack-model tts-llm <dir> <out>.ojpk --tts-quant int4|int8 --tts-device cpu`, named
  `<dir name>.<quant>.host.ojpk` and found through `OJAS_PACK_DIR`; the pack is memory-mapped and used in place.
* SNAC draws its noise from (seed, stage, position) as the card does, so streamed pieces agree with the whole utterance.
* `OJAS_CPU_ISA=scalar|avx2|avx512`, `OJAS_CPU_THREADS=n`, `OJAS_TTS_PROFILE=1` (time split between model and codec),
  `OJAS_STT_REPEAT=n`.

## Measurements

Ryzen 9 7900X (12 cores, AVX-512 with VNNI and BF16, no AMX), 30 GB RAM, shared machine at load average 5 to 9, threads
pinned to the 12 physical cores for the comparisons.

| Model | Ojas CPU | Reference on the same CPU | Peak RSS |
|---|---|---|---|
| Whisper large-v3-turbo, 3 s clip | 0.99 s warm (3.0x real time); was 15.4 s | faster-whisper int8: 3.58 s | 950 MB vs 1354 MB |
| Kokoro, 4.2 s of speech | 0.44 s (9.5x real time) | reference CPU: 0.38 s (11x) | 690 MB vs 1930 MB |
| Indic-Mio (8-bit), 3.8 s of speech | 1.47x real time, 16 ms per token | not measured | 890 MB |
| Veena (4-bit), 2 s of speech | 0.20x real time, 16.5 tokens/s | not measured | 1.8 GB |

The 3B models are bound by memory bandwidth: a token reads about 1.4 GB of weights, so about 25 to 30 tokens/s is the ceiling
without speculative decoding, against 84 tokens/s for real time with SNAC.
