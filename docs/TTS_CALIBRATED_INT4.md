# Calibrated four-bit weights for the audio-token models

Plain four-bit weights (a scale per 64 inputs, round to nearest with a search over five clipping levels) are not
good enough for Svara: the held-out logit error against bfloat16 is large and English and Hindi speech degrade
(see the numbers below). Calibrated weights choose the four-bit codes with GPTQ on the activations of real speech
sequences, keep the few layer matrices that four bits cannot hold in 8 bits, and load with no change to the kernels.

## Making them

```text
python tools/speech_quality/quantise_tts.py seqs  <model dir> seqs.pt --engine [--slice 12]
python tools/speech_quality/quantise_tts.py gptq  <model dir> seqs.pt model.g64.safetensors [--group 64] [--max-layers N]
python tools/speech_quality/quantise_tts.py sense <model dir> seqs.pt model.g64.safetensors model.k20.safetensors --keep 20
python tools/speech_quality/quantise_tts.py eval  <model dir> seqs.pt model.k20.safetensors     # logit error on held-out sequences
```

* `seqs`: the 96 sentences of `tools/speech_corpus/calibration.jsonl` (never scored by the gate) spoken by the engine itself
  with 8-bit weights; the prompt is built as the engine builds it and the sampled tokens come from `OJAS_TTS_DUMP`. Every sixth
  sequence is held out for `sense` and `eval`. Slices run under the shared card lock.
* `gptq`: layer by layer; the Hessian of each matrix group (q/k/v, o, gate+up, down) is accumulated from the activations that
  reach it through the layers already quantised; groups of 64 inputs, 1% damping, columns in order, a clipping search per group
  weighted by the Hessian diagonal. `--max-layers` stops after some layers and the same command continues, so a run can be cut
  into short card slots. The card holds the bfloat16 model during this stage.
* `sense`: for each of the 112 units (four per layer) the held-out KL divergence to bfloat16 that goes away when only that
  unit is put back to bfloat16, divided by the unit's size; the `--keep` best units are left out of the file. The gains are
  saved in `<file>.gains.json`, so another `--keep` is a file operation.

## The file

A safetensors file. For each quantised matrix `<checkpoint tensor name without .weight>`: `<name>.q` (int8, rows x inputs, codes
-8..7) and `<name>.s` (bfloat16, rows x inputs/64, the scale of every group of 64 inputs). The q/k/v matrices of a layer are
all present or all absent, as are gate and up. A matrix without codes is read from the checkpoint as int8. The header
metadata records `calibration` (the sentence set), `method` (`gptq-g64`, plus `+senseN` when N units were left out) and `group`.

```text
ojas tts-llm <model dir> <text> --tts-quant int4 --tts-weights model.k20.safetensors
```

## Packing

```text
ojas pack-model tts-llm <model dir> <out.ojpk> --tts-quant int4 --tts-weights model.k20.safetensors
ojas tts-llm <model dir> <text> --tts-quant int4 --tts-weights <out.ojpk>
```

The pack holds the nibbles in the tile16 layout, the 8-bit matrices (named in the pack's metadata as `kind:<name>`) and the
provenance (`cal_calibration`, `cal_method`, `cal_group`, `calibrated`). It loads in 12 s instead of 85 s from the
file and gives the same audio bytes. A pack is never taken for a plain one: plain packs are found by name (`<model>.int4.ojpk`),
a calibrated pack only by being named in `--tts-weights`, and a pack in another layout is refused with a warning.
