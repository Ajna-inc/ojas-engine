# Rumik-OSS-1 text to speech

`ojas tts-llm` and `ojas serve` speak with Rumik-OSS-1 straight from its published folder: the
bf16 safetensors are read as they are and quantised while loading. There is no conversion step.

Licence: the model weights are CC BY-NC 4.0 with an acceptable-use addendum (research and non-commercial use, evaluation here).
The bundled Mimi codec is CC BY 4.0. Everything specific to the model is in `crates/ojas-cli/src/tts_rumik.rs`,
the Cohere-style branches of `crates/ojas-cuda/src/tts_llm.rs`, and the checkpoint's `config.json`, so the
model can be replaced by another audio-token model without touching the rest.

## The model

A 36-layer decoder (hidden 2048, 16 query heads and 4 key/value heads of 128, MLP 11008, vocabulary 277404, tied
embeddings) of the Cohere2 family, which writes speech as flattened Mimi codec tokens: the eight codebooks of a
frame in order, then the next frame, 12.5 frames (100 tokens) per second of audio. The token of codebook `q` with code
`c` is `261008 + 8 c + q`; `</audio>` is 277394. The block differs from a Llama block in four ways:

* one LayerNorm (weight, no bias) feeds attention and the MLP, which run side by side and both add to the stream;
* the 27 sliding-window layers rotate queries and keys with interleaved (GPT-J) pairs, theta 50000; every fourth
  layer (full attention) has no rotary positions at all;
* a stop predictor (LayerNorm, linear to 512, GELU, linear to 1) on the last hidden state ends the speech when
  its sigmoid passes 0.5 (checked from the 9th token on);
* a final LayerNorm and the tied head; only the audio units and the end token are ever chosen, so the head keeps
  those 16387 rows.

Prompt: `[BOS] <text>Speaker: <description="happy, Hindi accent, steady pace"> text<audio>` (the description,
`[emotion]` tags and `<laugh>`, `<chuckle>`, `<sigh>` are part of the text). Speakers Ira, Aisha, Siya, Zoya. Sampling:
temperature 0.8, top-k 30, no penalty.

## How it runs

* Weights bf16, int8 (a scale per 128 inputs) or int4 (a scale per 64), made from the bf16 tensors at load, with
  the layouts and tensor-core kernels the other audio-token models use (`tts_llm.rs`).
* The interleaved rotary pairs are turned into the split halves the kernels rotate by reordering the rows of the
  query and key projections inside each head when they are read (query-key products do not change); the full-attention
  layers get all-zero rotation frequencies, which rotate nothing. The rotation itself is computed in float32 and rounded
  once, as the reference does.
* The LayerNorm, the stop predictor, the masking of ids that cannot be chosen and the replacement of the chosen token by
  the end token when the predictor fires are kernels in the recorded step: one graph replay and one four-byte read per
  token. Top-k sampling is on the card.
* The cache holds the full context for every layer. The sliding window is 4096 and the context is capped at 4096
  tokens (prompt and speech, about 40 s of audio), where the window cannot cut anything; a longer context is refused
  rather than approximated.
* The codec decodes the frames in pieces as they complete (2 frames, then 6) with the Mimi state kept on the card
  (`docs/CODEC_MIMI.md`), so a piece needs no overlap and no frame is decoded twice.

## Use

```
ojas tts-llm <rumik dir> '<description="happy, Hindi accent, steady pace"> नमस्ते, आज आपका दिन कैसा रहा?' --voice ira --out x.wav
   [--tts-quant bf16|int8|int4|int4e]   (default int8)  [--tts-temp 0.8] [--tts-top-k 30] [--tts-seed N]
   [--tts-max-tokens N] [--tts-frames 2,6]  [--snac <codec dir>]  (default: <rumik dir>/codec)
ojas serve <rumik dir> --port 8410      POST /v1/audio/speech {"input": ..., "voice": "ira", "stream": true, "response_format": "pcm"}
```

The route is the one of the other speech models: a streamed answer starts with the first decoded piece and a client
that closes the connection stops the generation within one token step.

## Checks

`tools/mimi/rumik_golden.py MODEL_DIR OUT.safetensors 'Ira: <text>' 40 cpu` runs the transformers model in bf16 on the
host, teacher-forced over its own greedy continuation (prompt of 37 tokens, 41 positions), and stores the logits of the
audio rows and the stop predictor's output. `cargo test --release -p ojas-cuda --test rumik_golden`
(`OJAS_RUMIK_DIR`, `OJAS_RUMIK_GOLDEN`, `OJAS_RUMIK_QUANT`) compares them. The tokenizer (a Cohere pre-tokenizer: digits
in threes from the right, words split by case with marks counted as letters) is checked against the reference
tokenizer on six prompts of Hindi, English, Telugu, Punjabi, Bengali digits and Hinglish
(`cargo test -p ojas-cli --bin ojas rumik`, `OJAS_TOK_GOLDEN`).

| weights | logits relative L2, mean (worst) | top-1 equal | stop decision equal | greedy tokens equal to the reference's |
|---|---|---|---|---|
| bf16 | 9.7e-3 (1.5e-2) | 40/41 | 41/41 | 4 of 40 (a near tie at the fifth token) |
| int8 | 1.9e-2 (3.0e-2) | 41/41 | 41/41 | 40 of 40 |
| int4 | 2.0e-1 (3.9e-1) | 33/41 | 41/41 | 2 of 40 |
| int4, edge layers int8 | 1.8e-1 (3.5e-1) | 33/41 | 41/41 | 2 of 40 |

The bf16 row is the arithmetic noise of two bfloat16 implementations (the reference ran on the host).

## Speed

RTX 3090 Ti, the card to ourselves (nothing but one other idle process), 27 December 2026, one Hindi sentence
(21 prompt tokens), median of 4 warm runs, seeded sampling at the model card's settings. The reference is the
transformers `generate_audio` in bfloat16 plus the bundled Mimi decoder, run the same minute
(`tools/mimi/rumik_ref_speed.py`).

| | tokens/s | real-time factor | first audio | peak card memory | load from the drive |
|---|---|---|---|---|---|
| transformers bf16 | 79 | 0.78x | whole sentence (not streaming) | 7.2 GB | 4.4 s (warm cache) |
| Ojas bf16 | 136 | 1.36x | 157 ms | 6.4 GB | 4.4 s |
| Ojas int8 | 215 | 2.15x | 129 ms | 3.8 GB | 2.9 s (42 s cold, drive cache dropped: first audio 248 ms) |
| Ojas int4 | 316 | 3.16x | 62 ms | 2.5 GB | 8.2 s (quantising) |

Real-time factor is seconds of audio per second of work (a higher number is faster). int8 is 2.7x and int4 is 4.0x the
reference's rate, and int8 fits the 4 GB aim. Peak memory is the whole card's use, including the other idle process (about
0.26 GB). A client that closes the connection stops generation 1.1 ms after the stop is raised
(a stop raised at 0.7 s had sent 1.12 s of audio). The server route measured 150 to 160 ms to the first bytes.

Whether int4 is good enough is decided by the speech-quality gate (word and character error of an Ojas speech
recogniser on the corpus), which was not finished; its int4 logits error (0.2) is large, so int8 is the default.

## Speech-quality gate (`tools/speech_quality.sh --model rumik`)

Whisper-turbo on the card as the judge, 93 clips per setting (every other sentence of the English, Hindi and Hinglish
sets, three seeds), against the reference pipeline's clips (same prompts, its own random stream, so the comparison is
statistical). Run on a shared card (another job on it). Error is the word error (English) or character error (Hindi,
Hinglish) of the recogniser in percent.

| group | reference reference | bf16 | int8 | int4 |
|---|---|---|---|---|
| English (45 clips) | 7.4 | 7.0 | 7.0 | 8.5 |
| Hindi (33) | 8.4 | 8.6 | 9.3 | 9.4 |
| Hinglish (15) | 60.5 | 60.5 | 67.1 | 54.6 |

Hinglish is high for every setting, the reference included: the recogniser writes Devanagari or Latin for the same
words, so that column is a noisy comparison only. The gate verdicts: bf16 passes everywhere. int8 fails English on
two outlier measures, both from one clip with 1.6 s of silence before the end (tail 1.56 s against a limit of 0.4,
repeat +0.033 against 0.020). int4 keeps the error rate but fails the spectral band-energy check by 0.1 to 0.2 dB on
English (+1.09, limit 1.0) and Hinglish (+1.34, limit 1.16). The mel distance column of the gate is not meaningful
for sampled speech (values above 1e5 appear for the reference too). Default shipped: int8.
