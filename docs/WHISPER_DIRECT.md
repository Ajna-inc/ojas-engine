# Whisper from the checkpoint folder

`ojas serve <dir>`, `whisper_gate <dir>`, `CudaWhisper::load` and `CpuWhisper::load` take a published Whisper folder
(`config.json` with `model_type` `whisper`, `model.safetensors` or the shards of `model.safetensors.index.json`, and
`tokenizer.json` or `vocab.json` + `merges.txt` + `added_tokens.json`) as it is. `Gguf::open_speech(path)` opens a folder or a
GGUF file; the folder is read through the same interface as a converted file:

* tensors are renamed to the loaders' names (the table of `convert_speech.py`, in `ojas-formats/src/whisper_dir.rs`), bf16 / f16 / f32
  are read from the file as stored and widened per tensor when read (no converted copy);
* metadata (`whisper.*`, token ids by name, vocabulary with added tokens and `<|unused_N|>` placeholders for padded ids) comes from
  `config.json` and the tokenizer files;
* the mel filter bank (Slaney, 80 or 128 bins from the config, checked against `preprocessor_config.json`) is computed at open.

On Tara the folder and the converted f32 file give identical tokens on the card and on the CPU (f32 oracle), and the same mel
difference to the host.

## Code-mixed mode

A model whose tokenizer has `<|mixedcode|>` (Tara) takes it after the language token: `<sot> <lang> <mixedcode> <transcribe> <notimestamps>`.
Server: form field / query `mode=mixedcode`, or `language=mixedcode` (Hindi in that mode); `/props` lists `modes`. A model without the
token answers 400. `whisper_gate --mixed`. The JSON of the route is unchanged.

## Tools

`tools/whisper_direct/`: `build_hindi_set.py` (synthetic Hindi/Hinglish clips, clean and telephone), `ref_hf.py` (the reference library fp16
greedy reference), `compare.py` (engine and reference, CER/WER per set), `draft_probe.py` (agreement of a small draft decoder).
Synthetic speech is weak evidence for a recogniser; the set holds no recorded Hindi. Roman-script Hinglish sentences cannot be scored
against Devanagari output and are listed apart.

## Decoder step

The 32-layer decoders already ran int8 per-row weights in one recorded graph with on-card argmax. This work batches the weight loads of
the step's matmuls (four 16-byte loads per lane in flight, issued before the layer norm), fuses the cache write into the self-attention
launch, and offers an L2 warm-up of the next matrix (`OJAS_STT_PREFETCH=1`, no measurable gain, off). Tokens are unchanged
(30 of 30 clips).

## Findings

* A tokenizer folder may hold copies of the control strings among its ordinary ids (BuzzASR: `<|startoftranscript|>` at 1 and at 51866);
  the loader takes the last match, which is the model's, in line with `added_tokens.json` and `generation_config.json`.
* A transcript may use the whole decoder context after its prefix. The earlier half-context cap cut Hindi transcripts of long
  sentences (a Hindi word costs several tokens); with the cap lifted the default int8 path gives the same tokens as the reference framework fp16 on
  28 of 28 Hindi clips of the subset, and the f16 settings give the same tokens at 1.45x the time.
* Draft probe (turbo decoder teacher-forced on Tara's tokens, 40 Hindi clips, 1710 tokens): 88.8% agreement; simulated tokens per
  target pass 2.6 (k=2), 3.6 (k=4), 4.5 (k=6). This is an upper bound on a speculative verifier; not built.

## Decoder step: launch-overlap and one-launch experiments (not kept)

Measured on a shared RTX 3090 Ti (sm_86), Tara, 8-token clip, step about 2.7 ms.

- Programmatic dependent launch (`griddepcontrol`) does not compile for sm_86 (it needs sm_90), so the
  kernel-to-kernel overlap it gives on newer cards is not available here.
- A persistent kernel running the whole 32-layer step with software grid barriers was built and checked
  for equal tokens. It was slower: 6.9 ms per step at 84 blocks, 8.1 ms at 168 blocks, against 2.7 ms for the
  recorded graph of about 290 kernels. Timing the stages inside the kernel gave about 235 us a layer;
  with the barriers removed the stages alone still summed to about 117 us a layer (3.7 ms a step), so the
  stage work itself, not the launches between stages, is the latency. The graph path stays the default.
- Consequence: the step is bound by the dependent chain of small matrix-vector products, not by bytes
  (about 416 GB/s achieved against a 936 GB/s floor), so fewer bytes per token (int4) helps less than
  doing several tokens per pass over the weights (speculative verification), which is the open lever.

## Verify pass (several tokens in one pass over the decoder weights)

`CudaWhisper::verify(tokens, pos)` runs 2 to 8 rows through the 32 layers at positions pos, pos + 1, ... in one pass:
the last accepted token first, then draft tokens. Each row attends to the cache up to itself and gets its own greedy
pick (the same text-token range and tie rule as the single-step pick). A draft token stands when the pick of the row before
it equals it; the pass's picks after the first mismatch are not used. Rollback costs nothing: cache rows past the accepted ones
are overwritten by the next pass or step. Arithmetic per row matches the single-step kernels (same summation order).

`whisper_gate --spec K` decodes through K-row passes with a draft that is the plain decode's own tokens with every fifth one
made wrong, and checks the result against the plain decode: 48 of 48 clips (Tara, Hindi set) give identical tokens.

Measured on a shared RTX 3090 Ti, Tara, per pass over a 17 s clip (single step 2.67 ms):

| rows | ms per pass | single steps worth |
|---|---|---|
| 2 | 3.8 | 1.4 |
| 4 | 5.0 | 1.9 |
| 8 | 7.2 | 2.7 |

After tiling the row kernels (four weight rows a warp, x through shared memory, weights converted once per piece) the pass
costs are 3.6 ms (2 rows), 4.2 (3), 4.4 (4), 5.7 (5) and 7.2 to 8 (8). In isolation the multi-row GEMV for the qkv matrix
takes about 18 us against 9.8 us for the single-row kernel and 7.2 us for the loads alone: the weight loads and the arithmetic
of all rows do not overlap, because every block starts together and the loads arrive before the sums begin.

Projection with the turbo decoder as draft (0.5 ms a draft step, agreement probe on 40 Hindi clips): 3 drafts and 4 rows
is about 1.9 ms a token against 2.67, about 1.4x on the decode steps; for a 6 s clip with the encoders in front, about 1.25x.

## Turbo-shaped Hindi fine-tunes (4 decoder layers) against Tara and stock turbo

Engine output scored on the synthetic Hindi/Hinglish set (124 clips: 84 Hindi, 16 Hinglish with Devanagari text, 24 Hinglish in
Roman script; clean and 8 kHz phone-band). The speech is synthetic, so this is weak evidence for recognition quality; no recorded
Hindi audio is available locally. Time is the engine's warm minimum on a shared card with nothing else running.

| model | Hindi CER / WER | Hindi phone CER | Devanagari Hinglish CER | Roman Hinglish CER | 3 s clip ms | 17 s clip ms | 3 s noise |
|---|---|---|---|---|---|---|---|
| Tara (default) | 5.8 / 6.3 | 5.9 | 64.6 (English words written in Devanagari) | not scorable | 155 | 685 | 207 tokens of invented names |
| Tara (mixed-code mode) | 15.5 / 10.4 | 15.7 | 0.0 | not scorable | 160 | about 650 | |
| stock turbo | 8.6 / 12.7 | 10.6 | 39.8 | not scorable | 43 | 130 | 4 tokens |
| turbo Hindi fine-tune (LoRA, Monsoon data) | 18.1 / 17.4 | 18.9 | 1.9 | not scorable | 43 | 130 | 4 tokens |
| turbo Hinglish fine-tune (Roman output) | not scorable (writes Roman) | | | 8.6 | 31 | 68 | 4 tokens |

The Hindi fine-tune writes common English-origin words in Latin letters (20 of 42 clean clips contain some), which a pure
Devanagari reference counts as errors; it also reads digits and currency less reliably. The Hinglish fine-tune answers Hindi
speech in Roman script ("Aapka kul bill 2,430 rupe hai"), so it needs a Roman reference. Engine and the reference framework fp16 agree within a point
of CER for all five. Long (over 10 s) Hindi clips: Tara CER 0.3, turbo 3.0, Hindi fine-tune 2.1.
