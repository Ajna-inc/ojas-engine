# Speech models without the CUDA toolkit

Text to speech (Kokoro, the audio-token models Veena and Svara with the SNAC codec) and speech to text
(Whisper) run with no CUDA toolkit, no `libnvrtc` and, on Ojas's own driver, no `libcuda` on the machine. The
program is a plain executable: `ldd ojas` lists the C library, the maths library and the compiler runtime
and nothing else. What it opens at run time depends on the driver chosen:

| driver | opened at run time | needs on the machine |
|---|---|---|
| vendor (default) | `libcuda.so.1` | the NVIDIA kernel module and its user library |
| own (`OJAS_CUDA_DRIVER=own`) | nothing | the NVIDIA kernel module only |

`libnvrtc` is opened only for a kernel that is in no kernel pack (a changed source, `OJAS_CUDA_WATCHDOG`,
`OJAS_NVRTC_OPTS`); `OJAS_NVRTC=0` forbids it and names the missing kernel instead. `libnvcuvid` is opened by
the video decoder only. No speech path uses cuBLAS, cuDNN, the CUDA runtime or NVML, and no build step
needs `nvcc`.

## The kernel pack

Every kernel the speech models launch is in the kernel pack as machine code for `sm_86` and `sm_89`
(`scripts/release/kernel_pack.sh <dir>`; 122 entries, 44 MB for both): the text-to-speech source (convolutions,
recurrence, norms, inverse STFT, split-K products), the audio-codec source, the audio-token model's source
(8-bit and 4-bit matrix-vector products, attention, token choice) and the `whisper` family together with the
families the encoder shares. Each is one fixed source, so nothing is generated per shape. An entry is named
by a hash of its source, so a changed source is not found and falls back to the compiler.

`OJAS_KERNEL_PACK=<dir>` names the pack (a `kernels` folder beside the program is found too). The vendor
driver loads a packed kernel as machine code as well, with no PTX and no compiler.

`kernel_pack::tests::every_way_to_a_kernel_is_accounted_for` fails when a new place asks for a kernel that no pack
covers.

## Packed model files

`ojas pack-model` writes a model the way the card holds it, so that opening it quantises and folds nothing:

```text
ojas pack-model whisper <model.gguf> <out.gguf>
ojas pack-model tts-llm <model dir> <out.ojpk> --tts-quant int4
ojas pack-model kokoro  <model dir> <out.ojpk>
ojas pack-model snac    <codec dir> <out.ojpk>
```

* Whisper: a GGUF with the same keys and tokenizer. The 8-bit matrices and their scales are stored
  (`<name>#q8`, `<name>#q8s`), made by the code the load uses; the decoder's matrices and the token table are F16. Serve it
  by its path. The encoder is held in 8 bits only, so `OJAS_STT_F16=1` needs the original file.
* Audio-token models: a flat file (`ojas_formats::flat`) with the 4-bit nibbles, bfloat16 scales, the 8-bit head
  rows, the norms and the whole token table (the prompt reads rows of it, so only the pages it touches are read).
* Kokoro and SNAC: a flat file of the folded f32 weights, instead of a pickle.

A flat pack is found as `kokoro.ojpk`, `snac_24khz.ojpk` or `<model dir name>.<quant>.ojpk` in `OJAS_PACK_DIR`, then
beside the model; it is used only if it was made for this checkpoint (the checkpoint's size for Kokoro and
SNAC; quantisation, head range and shape for the audio-token models), else the checkpoint is read with a
warning. `OJAS_PACK=0` ignores packs. The loaders map the file and ask the kernel to read ahead, so a cold disk
streams while the first tensors are uploaded.

A run on a pack is the same run: the packs hold the bytes the load computes (same code), and the outputs
(wav bytes, tokens) were compared with the original path.

## Check it yourself

`scripts/speech/hidden.sh [--no-libcuda] <command>` runs a command in a private mount namespace in which the
toolkit directories are empty and, with `--no-libcuda`, the vendor library is replaced by an empty file, and sets
`OJAS_NVRTC=0` and `OJAS_KERNEL_CACHE=0`. Nothing on the machine changes. `scripts/speech/cold_start.sh` times
the models cold (page cache emptied) and warm.

## Start-up time

Process start to the first result, RTX 3090 Ti, the toolkit hidden, kernels from the pack, the card quiet
(only the desktop's own use). "Cold" is the page cache emptied (`posix_fadvise DONTNEED`) just before the run;
the packs and the Whisper and audio-token models are on a USB hard disk (exFAT), Kokoro's checkpoint on an NVMe drive.
"Warm" is the run straight after.

| model | files read | cold | warm |
|---|---|---|---|
| Kokoro | `.pth` pickle, 327 MB (NVMe) | 2.4 s | 2.2 s |
| Kokoro | pack 327 MB, hard disk | 4.1 s | 0.85 s |
| Kokoro | pack 327 MB, NVMe | 1.06 s | 0.88 s |
| Whisper turbo | f32 GGUF 3.24 GB | 22.2 s | 3.7 s |
| Whisper turbo | packed GGUF 1.18 GB | 9.3 s | 1.7 s |
| Veena int4 (and codec) | safetensors 7.6 GB + codec pickle | 43.9 s | 7.5 s |
| Veena int4 (and codec) | pack 2.55 GB + codec pack 80 MB | 12.7 s | 1.3 s |

With the cache off and the compiler (the first start before kernel packs) Kokoro took 7.5 s on the same machine.
Kokoro's own load (the part inside the process) is 0.3 to 0.5 s from a pack; the rest is the card's context and
the kernel modules.

The cold figures of the packed files are limited by the disk (about 200 MB/s): the bytes read fell by a factor of 3
(Veena, Whisper), and the host work that remained was the quantisation (50 s of processor time for Veena at
load, 1.8 s now). Sizes: Whisper turbo 3.24 GB to 1.18 GB, small 0.97 GB to 0.56 GB, Veena and Svara
7.6 GB to 2.55 GB (the whole bfloat16 token table is in it, 0.96 GB, of which a run reads the rows of its
prompt), Kokoro 327 MB (the folded f32 weights), codec 80 MB.

## What was checked

With the toolkit hidden and `OJAS_NVRTC=0`, `OJAS_KERNEL_CACHE=0`:

| run | vendor driver | own driver, no `libcuda` |
|---|---|---|
| `ojas tts` (Kokoro), wav bytes against the compiled path | identical | identical |
| `ojas tts-llm` Veena int4, wav bytes | identical | identical |
| `ojas tts-llm` Svara int4, pack against checkpoint | identical | not run |
| Whisper turbo, tokens (`whisper_gate`) | identical | identical |
| `ojas serve` of the packed Whisper GGUF, transcription of a clip | correct text | not run |
| Kokoro, codec and audio-token golden tests | pass | not run |

Libraries loaded (`LD_DEBUG=libs`): vendor driver, `libcuda.so` only; own driver, none beyond the C, maths and
runtime libraries.
