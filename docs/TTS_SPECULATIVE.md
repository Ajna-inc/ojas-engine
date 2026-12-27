# Checking several audio tokens per pass over the weights: probe results

Goal: read the weights once for several tokens (speculative sampling: a draft proposes k tokens, one pass
checks them, accepted by the exact rule, so the output law is the target's own), to lift the speed above
the card's bandwidth ceiling for one token per pass. The probe asks first whether any draft is accepted
often enough to pay. It is not.

## Method

* `OJAS_TTS_DUMP=file ojas tts-llm <model> --batch jobs.jsonl ...` writes one JSON line per generated
  token: the token, the entropy of the sampler's distribution (softmax at the sampling temperature over the
  whole head) and the 16 most likely candidates with their probabilities.
* 20 texts of the gate corpus per model (`tools/speech_corpus/corpus.jsonl`, under 160 characters, seeds 1 to
  20), sampled as the CLI samples by default (Rumik: temperature 0.8, top-k 30; Veena: temperature 0.4,
  top-p 0.9), int8 weights. 8140 Rumik tokens, 5347 Veena tokens.
* `tools/tts_spec/probe.py` scores drafts offline. A dumped stream is a sample from the target, and a
  deterministic draft is accepted by the exact rule with probability p(token), so a draft token is accepted
  exactly when it equals the token the target sampled there. A pass with k drafts yields 1 + m tokens, m the
  leading drafts that match. Learnt drafts (tables over the previous tokens and the position in the frame)
  are scored leave-one-generation-out; their training data is the other 19 generations of the same model.
* `OJAS_TTS_EXIT_PROBE=12,18,24,..` measures the early-exit draft: the sum over tokens of min(p, q) between
  the whole model's distribution p and the one read after the first N layers through the final norm and the
  head (q), the acceptance of a draft sampled from q, mean over 200 sampled steps of 4 texts.

## How predictable the tokens are

| | Rumik-OSS-1 | Veena |
|---|---|---|
| mean top-1 probability | 0.44 | 0.63 |
| mean entropy | 2.17 nats | 1.19 nats |
| positions with top-1 above 0.9 | 5.4 % | 19.2 % |
| sampled token equals the most likely one | 46 % | 65 % |

The sampling noise itself caps every deterministic draft: even a draft that always proposes the target's own
most likely token (an upper bound no real draft reaches) is accepted only as often as the sample hits it.

## Tokens per pass (k draft tokens), Rumik

| draft | k=2 | k=4 | k=8 |
|---|---|---|---|
| copy the same codebook of the previous frame | 1.02 | 1.02 | 1.02 |
| suffix match over the generation (n up to 8) | 1.00 | 1.00 | 1.00 |
| table on slot and previous token(s), learnt leave-one-out | 1.02 | 1.02 | 1.02 |
| upper bound: the target's own top-1 as draft | 1.67 | 1.81 | 1.84 |

## Tokens per pass, Veena

| draft | k=2 | k=4 | k=8 |
|---|---|---|---|
| copy the same slot of the previous frame | 1.00 | 1.00 | 1.00 |
| suffix match | 1.00 | 1.00 | 1.00 |
| table on slot and previous token(s), learnt leave-one-out | 1.03 | 1.03 | 1.03 |
| upper bound: the target's own top-1 as draft | 2.08 | 2.51 | 2.79 |

## Early exit (the model's own first layers as the draft)

Acceptance of a draft sampled from the first N layers:

| Rumik (36 layers) | 12 | 18 | 24 | 30 | 34 |
|---|---|---|---|---|---|
| acceptance | 0.0003 | 0.0005 | 0.007 | 0.19-0.28 | 0.50-0.58 |

| Veena (28 layers) | 12 | 18 | 24 | 26 |
|---|---|---|---|---|
| acceptance | 0.005-0.02 | 0.01-0.04 | 0.04-0.10 | 0.11-0.21 |

A draft that is accepted at all is one that has run nearly every layer (34 of 36 layers cost 94 % of a
step), so there is nothing to win.

## Speed-up estimate

Tokens per pass divided by (1 + c), c the extra cost of checking k rows over one step (about 0.10 to 0.25
for the 8-column kernels, which read the weights once):

* every implementable draft: 1.02 to 1.03 tokens per pass, so 0.8 to 0.94 of the present speed: a loss.
* the unreachable upper bound: Rumik 1.67 times (k=8, c=0.10), Veena 2.5 times.

## Conclusion

Under sampling at the shipped temperatures the next token has too much entropy for a deterministic or
tiny-table draft to be accepted. A lossless gain would need a trained draft network that matches the
target's distribution (a stochastic draft with acceptance near sum min(p, q) of 0.8 or more), which means
distilling a draft model per target: a separate project, not built here. The verifier kernels were not built
because the probe does not support them.
