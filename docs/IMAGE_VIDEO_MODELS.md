# Image and video models

Ojas runs the transformers, text encoders and autoencoders of a set of image and video models on the CPU
(host references, used as the oracle for every check) and on CUDA, and exposes them through a C interface
(`crates/ojas-ffi/include/ojas.h`, library `ojas_ffi`). The interface carries a version number
(`ojas_abi_version()`, currently **11**), raised by one on every change of the header. A caller built against another
number must not use the library.

This page says what runs, how far each part has been checked, what it costs against a reference pipeline, and
under which licences the model files are published. Where something was only run on small random-weight models, the
table says so.

## How to read the marks

- **released**: run with the published weights; the result was compared with the reference pipeline's own result
  (a relative L2 error of one transformer pass, or a picture or clip compared by PSNR).
- **tiny**: run with small random-weight models written by the reference scripts of the development tree. This
  checks the arithmetic and the wiring of the whole network, not what a picture looks like. Limits used: relative L2
  of 0.02 on a host pass, about 5e-3 on a device pass, 0.03 for int8 files.
- **not run**: code exists or the file is read, but nothing was run on it.
- **missing**: nothing exists, or the interface refuses the file by name.

All measurements are from one machine with an RTX 3090 Ti (24 GB) and 30 GB of host memory. Nothing here was
measured on a second card, and no number is an estimate unless it says so.

## Models

| Model | Transformer | Text encoder | Autoencoder | LoRA | ControlNet |
|---|---|---|---|---|---|
| LTX-2.5 (video and audio) | released (clips against the reference pipeline) | released (Gemma 4) | released (video and audio) | tiny (LTX-2.5 adapters on the blocks and ends) | missing |
| LTX 2.3 (video and audio) | tiny: bf16 and fp8 files are read, the one-file checkpoint opens; host 7e-7 (bf16), 9e-5 (fp8); card 1.7e-4 to 2.2e-4. No released file run | tiny (Gemma 3 at every layer, feature extractor, connectors) | tiny: convolutional video autoencoder, audio autoencoder and vocoder, latent upscalers (x2, x1.5, temporal x2) | missing | missing |
| Z-Image-Turbo | released (1024x1024 pictures) | tiny (six targets); released encoder 0.0005 to 0.003 | released | tiny (all kinds and names) | tiny |
| FLUX.2 klein 4B | released (0.004 from f32; the reference's bf16 is 0.025) | tiny | released | tiny | none exists for this size |
| Krea-2 Turbo | released (0.034; the reference's bf16 is 0.17) | tiny | tiny | tiny | missing |
| Qwen-Image 2.1 Turbo | tiny; released file only timed (0.73 s a step at 1024x1024) | tiny | tiny | tiny | tiny |
| Qwen-Image (original) | released (one pass 0.011 from the reference, picture at 48.4 dB; 1.17 s a pass) | tiny (Qwen2.5-VL) | the reference's own | tiny | missing |
| Qwen-Image-Edit (2509, 2511) | tiny (reference pictures by index); released file not run | tiny (Qwen2.5-VL with reference pictures) | the reference's own | tiny | missing |
| FLUX.1 dev and schnell (fp8) | released, through the reference pipeline's server | tiny (T5-XXL on Ojas) | the reference's own | released (several LoRA name layouts) | missing |
| SDXL base and fine-tunes | released (pictures at 25 to 49 dB from the reference) | released (clip skip 1 and 2) | released | released (kohya and diffusers-name LoRAs; LCM-LoRA at 44 dB) | released (depth) |
| SD 1.5, SD 2.x, SDXL refiner, v-prediction and inpainting UNets | tiny | tiny | tiny | tiny | tiny |
| SD3 and SD3.5 (large and medium) | tiny; no released file run | the reference's own | the reference's own | untested | missing |
| Chroma | tiny; released file not run | tiny (T5-XXL without padding) | the reference's own | tiny | missing |
| MOSS-Image | tiny; released file not run | tiny (Qwen3.5) | the reference's own | tiny | missing |
| Lumina-Image 2 and PixArt (Alpha, Sigma) | tiny; released files not run | tiny (Gemma 2 for Lumina) | the reference's own | tiny | missing |
| AuraFlow, HiDream-I1, Kandinsky 5 Image Lite | tiny (host 3e-6 to 5e-6, card 6e-4 to 2.7e-3); released files not run | not run | not run | tiny | missing |
| Hunyuan-DiT (v1 layout) | tiny (host 2e-6, card 1.2e-3 to 1.9e-3); released file not run | not run | not run | tiny (adapters match merged weights) | tiny, host and card |
| Cosmos-Predict2 and Anima | tiny (host 5e-7, card 1.3e-3); released files not run | not run (the Anima adapter is on the host) | not run | not run | missing |
| OmniGen2 | tiny, host and card, with reference pictures; released file not run | not run | not run | not run | missing |
| SeedVR2 (3B and 7B layouts) | tiny, host only (a clip at a time); no card path, released file not run | not applicable | tiny, host only (whole clips, tiled) | not applicable | not applicable |
| T2I-Adapter (SDXL and SD 1.5 layouts) | not applicable | not applicable | not applicable | not applicable | tiny, host only |
| Wan 2.2 TI2V 5B | released (whole clips; 46.1 dB against the reference) | released (UMT5-XXL, int8) | released | released, through a server | missing |
| Wan 2.2 T2V 14B (two experts, fp8) | released, both experts, 11 cases (1.1e-3 and 3.9e-3) | released | tiny | released, through a server (4-step adapters) | missing |
| Wan 2.1 T2V 1.3B | released (27.1 dB against the reference, SSIM 0.956) | released | released | tiny | missing |
| Wan 2.1 and 2.2 image-to-video, Fun control, first-last-frame | tiny; no released image-to-video file run | as above | as above | tiny | missing |
| MiniMax-H3 (pruned) | released: one clip end to end (below) | tiny; released 27 GB encoder streamed in the clip | tiny | missing | missing |
| MiniMax-H3-Image | tiny (six stacked heads); no released file run | tiny | missing | missing | missing |
| Real-ESRGAN, ESRGAN and other RRDB upscalers | released | not applicable | not applicable | not applicable | not applicable |

Wan files of other kinds (VACE, camera, S2V, HuMo, Animate, SCAIL) are refused by their kind rather than loaded wrongly.

## Speed and memory against the reference pipeline

Measured on released weights, one RTX 3090 Ti. "Reference" is the reference pipeline running the same model with
its own default dtype. The step graph that makes the FLUX.2 and Z-Image numbers is on by default and off with
`OJAS_DIT_GRAPH=0`. These numbers were taken before the last round of changes was merged and were not repeated
afterwards; the checks run after the merge are correctness checks only.

One transformer step (median of five):

| Model | Reference | Ojas | |
|---|---|---|---|
| FLUX.2 klein 4B, 64x64 latent, 512 words | 0.520 s | 0.395 s | 1.32x faster |
| Krea-2 Turbo int8, 128x128 latent | 2.286 s | 0.960 s | 2.38x faster |
| Z-Image Turbo int8, 128x128 latent | 1.198 s | 0.532 s | 2.25x faster |
| Wan 2.2 5B fp16, 13 frames, 44x80 | 2.077 s (1.510 s with the reference's fast f16 sums) | 1.766 s | 1.18x faster than the default, 1.17x slower than the fast setting |
| Qwen-Image fp8, 1024x1024 | 1.18 s | 1.17 s | equal; was 3.5 s before the split product was reworked |

Whole runs:

| Run | Reference | Ojas |
|---|---|---|
| FLUX.2 klein 4B, 1024x1024, 4 steps: next picture / peak card memory | 2.81 s / 18.6 GB | 2.21 s / 11.7 GB |
| FLUX.2 klein 4B: peak host memory | 17.8 GB | 8.3 GB |
| Krea-2 Turbo 1024x1024: next picture / peak host memory | 18.8 s / 19.4 GB | 8.6 s / 4.8 GB |
| LTX-2.5 22B int8, 1280x704, 121 frames: next clip / peak host memory | 153 s / 26.8 GB | 58 s / 16.3 GB (71 to 82 s / 14.8 GB with the host cache capped) |
| FLUX.1 schnell 1024x1024, 4 steps: next picture / peak host memory | 4.8 s / 18.8 GB | 4.2 s / 1.7 GB after loading |
| FLUX.1 dev, 20 steps | 22.6 s | 19.4 s |
| SDXL, 30 steps at 1024x1024 (sampling only) | 6.8 s (225 ms a step) | 5.0 s (165 ms a step) |
| Wan 2.2 5B with an adapter, through a server, 832x480, 49 frames, 20 steps / card memory | 32.9 s / 22.9 GB | 27.2 s / 11.0 GB |
| Wan 2.2 14B with 4-step adapters, through a server, 832x480, 81 frames: a step / card memory | not recorded / 22.3 GB | 21.8 s / 18.0 GB |
| Wan 2.1 1.3B, 832x480, 49 frames, 20 steps: next clip | 79.8 s | 77.8 s |

Picture and clip differences from the reference are not zero, and the reference's own bf16 rounding is of the same
order as the difference in several rows; the table above gives the figure each time.

### MiniMax-H3 on released weights

One clip, 704x384, 41 frames, 4 Euler steps, on the 24 GB card with 30 GB of host memory. It was not compared with the
reference pipeline: its 27 GB text encoder does not fit beside the system in that much memory.

| Stage | Time | Card peak | Host peak |
|---|---|---|---|
| Text encoder (27 GB, streamed, cold disk) | 158.8 s; the same prompt again from the cache 10.1 s | 1.0 GB | 3.9 GB |
| Transformer, 4 steps | first step 139 s (21 GB read), then 2.4 s a step | 19.8 GB | 2.5 GB |
| Video decode (56 frames) | 69.7 s | 5.5 GB | 3.7 GB |
| Audio decode (2.3 s, stereo) | 2.4 s | 0.8 GB | 3.7 GB |

## Licences of the model files

The licence of this repository covers its code only. Every model file keeps the licence its publisher gave it; read
the model page before use.

- Apache-2.0: Z-Image-Turbo, FLUX.2 klein 4B, Wan 2.2, Qwen-Image and Qwen-Image-Edit, Chroma, MOSS-Image, FLUX.1
  schnell.
- Non-commercial or gated: FLUX.2 dev and klein 9B, FLUX.1 dev (local testing only), SD3 and SD3.5 (Stability AI
  Community Licence).
- "Other" licence, to be read before any use beyond local testing: Krea-2, Qwen-Image 2.1, MiniMax-H3.
- SDXL and its fine-tunes: the OpenRAIL++-style licence named on each model page.

## Not done

- Released-weight runs for LTX 2.3, SD3 and SD3.5, Chroma, MOSS-Image, Lumina-Image 2, PixArt, AuraFlow, HiDream-I1,
  Kandinsky 5, MiniMax-H3-Image and the Wan image-to-video files.
- Speed and memory for the models added last; the table above covers the others.
- ControlNet for FLUX.2, Krea-2, Wan and the FLUX.1 family.
- CPU-only image and video generation at a useful speed: the CPU paths exist as references and are slow.
