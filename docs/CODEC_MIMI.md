# Mimi codec decoder

The decoder half of Kyutai's Mimi neural audio codec (CC BY 4.0), on the host (`ojas_cpu::mimi`) and on the
card (`ojas_cuda::mimi`). It turns residual-quantiser codes at 12.5 Hz into 24 kHz audio. It reads the
Hugging Face `MimiModel` safetensors as they are: `codec/model.safetensors` and `config.json` of a checkpoint
that bundles the codec, or the `kyutai/mimi` folder. No conversion step.

## What it computes

1. Codebook lookup. Row 0 is the semantic quantiser; rows 1 to `num_quantizers - 1` are the acoustic ones. The
   embedding of a code is `embed_sum / max(cluster_usage, 1e-5)`. Each group is summed, projected
   (`output_proj`, 256 to 512, no bias) and the two projections are added. The number of rows used is the number of
   codebooks the stream carries (8 for the speech model that bundles the codec), not the 32 the codec has.
2. A depthwise causal 2x upsampling (kernel 4, stride 2, no bias): 12.5 Hz to 25 Hz.
3. An 8-layer decoder transformer: LayerNorm (weight, bias), 8 heads of 64, rotary positions (split halves,
   theta 10000), attention over the last 250 positions, layer scale on both residual branches, exact GELU MLP.
4. A SEANet decoder: causal convolution (7), then four stages (ELU, transposed convolution of stride 8, 6, 5, 4,
   one residual unit of convolutions 3 and 1) and a last convolution (3), with the weight norm already folded
   into the weights in the checkpoint.

Everything is causal, so a stream is decoded in pieces: the state (one history of `kernel - 1` inputs per
convolution, the `kernel - stride` unfinished outputs of each transposed convolution, the last input of the
upsampling, and the transformer's key and value rows) is kept between calls and the pieces join exactly as one
pass over all frames would. No frame is decoded twice and no context is re-computed.

## API

Host: `ojas_cpu::mimi::Mimi::load(dir, Some(num_quantizers))`, `decode(&codes)`, or `new_state()` and
`decode_chunk(&mut state, &codes)` with `codes[quantiser][frame]`.

Card: `ojas_cuda::mimi::CudaMimi::new(dir, Some(num_quantizers))`, `decode`, `new_state()` and
`decode_chunk(&mut state, &codes)`. The kernels are in `mimi_kernels.rs`; the dense convolution and the matrix
product are those of the SNAC decoder. The key and value rings hold 1024 positions (the 250-position window and a
chunk of up to 128 frames); longer chunks are split. Weights are float32 on the card (about 0.2 GB).

## Checks

`tools/mimi/mimi_golden.py CODEC_DIR WAV OUT.safetensors 8 20` encodes a wave with the codec's own encoder and
decodes the codes with transformers `MimiModel.decode`; the tests read that file (`OJAS_MIMI_DIR`,
`OJAS_MIMI_GOLDEN`). 156 frames of real codes (12.5 s), 8 quantisers:

| check | relative L2 | max abs |
|---|---|---|
| host against transformers | 7.9e-7 | 2.4e-6 |
| card against transformers | 8.0e-7 | 2.8e-6 |
| host, chunks of 2, 1, 3, 17, 50, 1, 80 frames against one pass | 0 (bit-exact) | 0 |
| card, chunks of 1, 2, 1, 3, 17, 50, 1, 80 frames against one pass | 2.8e-8 | 1.5e-7 |

The 156 frames are 312 positions after the upsampling, so the 250-position window is exercised.

```
cargo test --release -p ojas-cpu  --test mimi_golden -- --nocapture
cargo test --release -p ojas-cuda --test mimi_golden -- --nocapture
```
