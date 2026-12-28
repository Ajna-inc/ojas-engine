<p align="center">
  <img src="assets/ojas.png" alt="Ojas Engine" width="128">
</p>

<h1 align="center">Ojas Engine</h1>

<p align="center">
  A Rust inference engine for GGUF language models, speech models and ONNX vision models,<br>
  built on its own Metal, CPU, CUDA and Vulkan kernels.
</p>

It runs dense, mixture-of-experts and recurrent decoder graphs with speculative decoding and
disk-streamed experts, executes detector and OCR models through a shared vision IR, and includes
a define-by-run training tape for the detectors it serves. Image and video diffusion models
(LTX, Wan, Z-Image, FLUX, Qwen-Image, SDXL and others) run through a C library on CUDA, with CPU
reference implementations beside them; [docs/IMAGE_VIDEO_MODELS.md](docs/IMAGE_VIDEO_MODELS.md)
says which are checked against released weights and which only on small test models. Text to speech
(Kokoro, Veena, Svara, Indic-Mio, Rumik) and speech to text (Whisper) run on the card or on the CPU alone;
see [Speech](#speech).

## Build

The repository pins Rust 1.98.0 in `rust-toolchain.toml`; 1.98 is also the minimum supported
version.

```sh
cargo build --locked --release          # target/release/ojas
cargo build --locked --release --features cuda   # adds the CUDA decoders and vision backend
```

The Metal decoders are macOS-only and are gated at the manifest level, so the `ojas` binary
builds on Linux and Windows with the CPU path. An Apple Silicon Mac with Apple's developer tools
gets Metal automatically. No CUDA toolkit is needed to build or to run.

### What the machine needs

| build and device | needs on the machine |
|---|---|
| default build, CPU | nothing: the program is a plain executable (`ldd` lists the C library, the maths library and the compiler runtime) |
| `--features cuda`, `OJAS_CUDA_DRIVER=own` | the NVIDIA kernel module (`nvidia.ko`) and its device files; no `libcuda`, no CUDA toolkit, no NVRTC |
| `--features cuda`, default driver | the NVIDIA kernel module and `libcuda.so.1` |

With the own driver Ojas opens the card's device files itself, so no NVIDIA user-space library is loaded; the
speech models, the picture and video models and the language models are checked this way, with output identical to the
`libcuda` path. The CUDA video decoder is the exception: it opens `libnvcuvid`.
Kernels come from a prebuilt kernel pack (`scripts/release/kernel_pack.sh <dir>`, named by `OJAS_KERNEL_PACK`);
a kernel that is in no pack is compiled with NVRTC, which is opened only then, and `OJAS_NVRTC=0` forbids it.
The speech models (text to speech, speech to text) also run on the CPU alone; see `docs/SPEECH_CPU.md` and
`docs/SPEECH_NO_CUDA.md`.

## Usage

```
ojas run    <model.gguf> [prompt]     generate once and exit
ojas chat   <model.gguf>              interactive conversation
ojas serve  <model.gguf>              OpenAI-compatible HTTP server
ojas bench  <model.gguf> [prompt]     measure tokens/s
ojas ocr    <model.gguf> <page|dir>   transcribe page images (needs --mmproj)
ojas tokenize <model.gguf> [text]     show the token split
ojas info   <model.gguf|.onnx>        architecture, tensors and metadata

ojas detect <model.onnx> <image|dir>  object detection
ojas plate  <det.onnx> <rec.onnx> <dict.txt> <image|dir>   detect and read plates
ojas vision-serve <model.onnx>        HTTP detector
ojas vbench <model.onnx>              vision forward-pass timing

ojas transcribe <model> <clip.wav>    speech to text for one clip (--lang, --device)
ojas tts    <model dir> <text>        text to speech, 24 kHz WAV (--voice --out --tts-device)
ojas tts-llm <model dir> <text>       audio-token text to speech (Veena, Svara, Rumik, Indic-Mio)
ojas pack-model <kokoro|snac|whisper|tts-llm> <model> <out>   write a speech model as one flat file the card loads fast

ojas video  <model folder> <prompt>   LTX audio-video (CUDA; --image --enhance --size --frames --out)
ojas video-serve <model folder>       the same over HTTP, models kept loaded
ojas decide <model.gguf>              typed decisions from a decision model
```

`run`, `chat`, `serve`, `bench`, `tokenize` and `info` work on every platform: they select Metal
on Apple Silicon, CUDA on an NVIDIA build, and the CPU decoders otherwise. The swarm commands
(`worker`, `pipe-test`) are Metal-only and compile out where there is no Metal.

```sh
# one-shot generation
ojas run model.gguf "What is the capital of France?" -n 64

# chat, with a system prompt and a fixed seed
ojas chat model.gguf -sys "You are terse." --temp 0.7 --seed 1

# OpenAI-compatible server
ojas serve model.gguf --host 0.0.0.0 --port 8080

# page transcription through a vision projector
ojas ocr model.gguf pages/ --mmproj mmproj.gguf

# detection and plate reading
ojas detect yolo11n.onnx frames/ --conf 0.25 --json
ojas plate plate-v9t-384.onnx rec.onnx dict.txt frames/
```

Engine flags may appear anywhere on the command line and are removed before a subcommand reads
its positionals. They use the names common to GGUF tools where one exists.

### Loading

| flag | effect |
|---|---|
| `-c`, `--ctx-size N` | context positions to allocate |
| `-b`, `--batch-size N` / `-ub`, `--ubatch-size N` | prefill batch and micro-batch |
| `-cram`, `--cache-ram GB` | KV cache budget |
| `--mmap` / `--no-mmap` | memory-map weights, or read them |
| `--mlock` / `--no-mlock` | lock the resident skeleton |
| `--warmup` / `--no-warmup` | run a warm-up pass before timing |
| `-ngl`, `--n-gpu-layers N` | layers to place on the GPU |
| `--mmproj FILE` | vision projector, required by `ocr` |
| `-md`, `--model-draft FILE` | speculative draft model |
| `--device auto\|metal\|cuda\|cpu` | backend; `cuda` needs `--features cuda` |

### Precision and experts

| flag | effect |
|---|---|
| `--precision N` | decoder precision tier (default: 3 for dense models, 4 for models with experts, whose weights stream from disk) |
| `--mixed-q4 …` | mixed-precision presets applied at load |
| `--q4-head` / `--no-q4-head` | quantize the output head |
| `--q4-ffn-down` / `--no-q4-ffn-down` / `--q4-ffn-down-last N` | quantize FFN down projections |
| `--moe-dbuf` / `--no-moe-dbuf` | double-buffer expert streaming |
| `--top-k-experts N` | experts routed per token |
| `--resident` / `--stream` | hold experts resident, or stream them from disk |

### Generation

`-n`/`--predict`, `-p`/`--prompt`, `-f`/`--file`, `-sys`/`--system`, `--raw` (skip the chat
template), `--temp`, `--top-p`, `--top-k`, `--repeat-penalty`, `--repeat-last-n`, `-s`/`--seed`.

### Serving and vision

`--host`, `--port`, `--token` / `--token-file` (bearer auth), `--trust CIDR` (networks that skip
auth), `-r`/`--reps` (bench repetitions), `--conf`, `--iou`, `--json`, `--ocr-norm`,
`--vision-device`.

`ojas serve` exposes `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health` and
`/props`, plus bare `/completion` and `/completions`, a Messages API at `/v1/messages` (with
tool calls and token counting), `/ready` and `/metrics`. Token log-probabilities, tool calls and
image inputs (`image_url` parts through the vision projector) are accepted on the completion
routes. When the loaded file is not a language model the same server answers for it instead:
`/v1/embeddings`, `/v1/rerank`, `/v1/classify`, `/v1/translate`, `/v1/audio/transcriptions`,
`/v1/audio/speech`, `/v1/ocr` or `/v1/systemone`, depending on the kind of model. A listener bound beyond loopback
requires a bearer token, and can speak TLS when given a certificate and key. `ojas vision-serve`
exposes `/v1/detect`, `/v1/models` and `/v1/health`.

### Models on disk

Split models are opened through their first shard (`...-00001-of-00003.gguf`); every numbered
sibling must be present. A draft model in an adjacent `MTP/` directory is discovered
automatically and checked for compatible metadata; `OJAS_MTP` selects one explicitly and
`OJAS_NO_SPEC=1` turns speculative generation off.

### Environment

Every knob is also an `OJAS_*` environment variable, defined with its default in
`crates/ojas-core/src/config.rs`. Boolean flags generally test for presence, so unset them to
disable rather than assigning `0`.

| variable | effect |
|---|---|
| `OJAS_CTX` | context positions |
| `OJAS_KV_GB`, `OJAS_EXPERT_CACHE_GB` | KV and expert-cache budgets |
| `OJAS_MTP`, `OJAS_NO_SPEC` | draft model; disable speculative decoding |
| `OJAS_MMPROJ` | vision projector |
| `OJAS_NO_MMAP`, `OJAS_PREWARM`, `OJAS_UBATCH`, `OJAS_TOPK` | loading and decode behaviour |
| `OJAS_PREFILL_CB_LAYERS` | layers per GPU command buffer during prompt processing (default 1; 0 keeps each chunk in one) |
| `OJAS_CACHE_DIR` | compiled-kernel cache |
| `OJAS_LOG` | log level, e.g. `OJAS_LOG=debug` |

## Language models

Dense, mixture-of-experts and recurrent decoder graphs, with mixed GGUF tensor types dispatched
per format and role. Experts can be streamed from disk rather than held resident, which is what
lets a model larger than VRAM run in a bounded resident set. Speculative decoding through a
multi-token-prediction draft head participates in greedy generation behind a runtime gate, with
state rollback on rejection and in-memory prefix reuse across requests.

Which quantization formats and operations are available varies by backend.

## Vision

`ojas-vision` imports ONNX graphs into a small IR, plans them, and executes on the CPU operator
set, CUDA, or Vulkan. The CPU executor is the numerical oracle: device backends are checked
against it per node. Detector families (YOLO, RT-DETR, D-FINE) and a two-stage plate reader
(detector, then CTC recognizer) run through one `Model` entry point. Model provenance, hashes
and licences are recorded in [models/MANIFEST.md](models/MANIFEST.md) — note that some listed
weights are AGPL-3.0 and need a permissive swap before production use.

## Speech

| task | models | how |
|---|---|---|
| text to speech | Kokoro-82M | `ojas tts <dir> "text"` ([docs/TTS_KOKORO.md](docs/TTS_KOKORO.md)) |
| text to speech with an audio-token language model | Veena, Svara-TTS, Indic-Mio, Rumik-OSS-1 | `ojas tts-llm <dir> "text"` ([Indic-Mio](docs/TTS_INDIC_MIO.md), [Rumik](docs/TTS_RUMIK.md), [calibrated 4-bit weights](docs/TTS_CALIBRATED_INT4.md)) |
| speech to text | Whisper (small, large-v3-turbo) and fine-tunes of its shape, such as Tara | `ojas transcribe <model.gguf> clip.wav` ([docs/STT_GPU.md](docs/STT_GPU.md), [docs/WHISPER_DIRECT.md](docs/WHISPER_DIRECT.md)) |

The language-model voices take 8-bit or 4-bit weights; the 4-bit ones come either from a plain rounding or from a
calibrated file. `ojas pack-model` writes a model as one flat file that loads quickly. A server started with
`--voice-stt` and `--voice-tts` also answers `GET /v1/voice`, a WebSocket in which the caller's speech goes in and the
reply comes out, and a caller who speaks over a reply stops it ([docs/VOICE_ROUTE.md](docs/VOICE_ROUTE.md)). On the CPU
alone the same models run through integer kernels ([docs/SPEECH_CPU.md](docs/SPEECH_CPU.md)); with a card and no CUDA
toolkit see [docs/SPEECH_NO_CUDA.md](docs/SPEECH_NO_CUDA.md).

A quality gate compares the output with the models' own reference pipelines and records where a model falls short
([docs/SPEECH_QUALITY.md](docs/SPEECH_QUALITY.md)).
Model files have their own terms and are not included: Rumik-OSS-1 is licensed for non-commercial use only.

## Image and video models

`ojas-diffusion` holds host (CPU) implementations of the transformers, text encoders and autoencoders of
the supported image and video models; they are the numerical oracle. `ojas-cuda` runs the same networks on
the card, and `ojas-ffi` exposes both as a C library (`crates/ojas-ffi/include/ojas.h`, built as a shared
library with `cargo build --release -p ojas-ffi`). The header carries an interface number,
`ojas_abi_version()`, raised on every change; a caller built against another number must not use the
library. A file can be identified from its header alone (`ojas_probe`), and adapters (LoRA, LoKr, LoHa) apply
beside the weights.

The device paths need an NVIDIA card; which user-space libraries they load is in
[What the machine needs](#what-the-machine-needs). The CPU
implementations are references: they check the device paths and are far too slow to generate with.
Released-weight checks and measured speed and memory against a reference pipeline are in
[docs/IMAGE_VIDEO_MODELS.md](docs/IMAGE_VIDEO_MODELS.md); models whose released files were never run
are marked there.

## Training

`ojas-learn` is a define-by-run tape over a small primitive set. The CPU backend is the
reference — gradients there are checked against finite differences — and every device backend
(`cuda`, `metal`, behind features of those names) is checked against the CPU backend primitive
by primitive. It carries DETR-family training: the D-FINE decoder and hybrid encoder, the DEIM
criterion, augmentation policies and AdamW parameter groups, each with a parity example that checks
one training step against the reference implementation.

`training/` holds the PyTorch recipes and pipeline scripts used to produce detector
checkpoints, and `scripts/` the evaluation and export tooling. Both expect datasets and
checkpoints at local paths you supply; nothing here downloads them.

## Tests

```sh
# full suite, on a Mac with Metal development support
cargo test --locked --workspace

# portable logic and file-format tests, no model download
cargo test --locked -p ojas-core -p ojas-formats -p ojas-tokenize -p ojas-cpu
```

Model-dependent tests skip when `OJAS_TEST_GGUF` is unset; point it at a compatible small local
model to exercise those paths. Set `OJAS_REQUIRE_MODEL_TESTS=1` to make a missing fixture a
failure instead of a skip. Missing baselines fail; recording one requires an explicit
`OJAS_REGOLD=1`, which must stay out of verification jobs. The default tests do not cover every
GPU kernel.

[scripts/release/README.md](scripts/release/README.md) documents the independent comparison
tools, which record full-vocabulary logits and tokenizer agreement against a separately
installed reference engine.

## Layout

| Crate | Purpose |
|---|---|
| `ojas-core` | Shared traits, configuration, quantization code generation |
| `ojas-formats` | GGUF, safetensors and quantization readers |
| `ojas-tokenize` | Tokenization and built-in prompt formatting |
| `ojas-arch` | Architecture descriptions |
| `ojas-cpu` | CPU kernels and the numerical oracle |
| `ojas-metal`, `ojas-cuda`, `ojas-vulkan` | GPU backends |
| `ojas-models` | Decoder graphs, state, expert streaming |
| `ojas-infer` | Generation, sampling, speculative decoding |
| `ojas-vision` | ONNX import, vision IR and execution |
| `ojas-decision` | Typed decision models and their request handling |
| `ojas-grammar` | Grammar and JSON-schema constrained output |
| `ojas-diffusion` | Image and video model references on the CPU (transformers, text encoders, autoencoders) |
| `ojas-ffi` | C library over the image, video, text-encoder and vision paths |
| `ojas-video` | H.264 and H.265 parsing for hardware decode |
| `ojas-gpu-rm` | A userspace NVIDIA compute driver over the resource-manager interface, selected with `OJAS_CUDA_DRIVER=own` |
| `ojas-learn` | Training tape and DETR-family training |
| `ojas-cli` | The `ojas` binary |
| `ojas-train`, `ojas-swarm` | Distributed execution experiments |

## Releases

There are no prebuilt binaries or installers yet: the engine is built from source as described above. The
text-model path runs on the CPU without a GPU; the image and video models need an NVIDIA GPU to be usable.

## Licence

The engine is [MIT](LICENSE). Model files have their own terms and are not included here — see
[models/MANIFEST.md](models/MANIFEST.md). Material derived from other projects is recorded in
[third_party/](third_party/README.md), which retains the ggml and PyTorch notices.
[CONTRIBUTING.md](CONTRIBUTING.md) describes what evidence a kernel or model change needs.
