"""How often a small Whisper decoder would have guessed the large model's tokens: a draft for speculative decoding.

    draft_probe.py <draft-dir> <target-ref.jsonl> <jobs.jsonl> [--k 4]

The target's greedy tokens (ref_hf.py output) are fed to the draft model teacher-forced, and the draft's own greedy pick at each
position is compared with the target's token. Then the loop of speculative decoding is simulated on those agreements: the draft
proposes up to k tokens, the target checks them in one pass and always adds its own next token, so a pass yields 1 + the length
of the agreeing run. Reports per-token agreement, tokens per target pass, and the target passes saved.
"""
import json
import sys

import numpy as np
import torch
from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperTokenizerFast

a = sys.argv[1:]
src, ref, jobs = a[0], a[1], a[2]
ks = [int(x) for x in a[a.index("--k") + 1].split(",")] if "--k" in a else [2, 4, 6]
fe = WhisperFeatureExtractor.from_pretrained(src)
tk = WhisperTokenizerFast.from_pretrained(src)
m = WhisperForConditionalGeneration.from_pretrained(src, torch_dtype=torch.float16).to("cuda").eval()
tid = tk.convert_tokens_to_ids
sot, trn, nts, eot = tid("<|startoftranscript|>"), tid("<|transcribe|>"), tid("<|notimestamps|>"), tid("<|endoftext|>")
J = {json.loads(l)["id"]: json.loads(l) for l in open(jobs)}
agree, total, runs = 0, 0, {k: [0, 0] for k in ks}
for line in open(ref):
    r = json.loads(line)
    toks = r["tokens"] + [eot]
    x = torch.tensor([[sot, tid("<|hi|>"), trn, nts] + toks[:-1]], device="cuda")
    f = fe(np.fromfile(J[r["id"]]["file"], dtype="<f4"), sampling_rate=16000, return_tensors="pt").input_features.to("cuda", torch.float16)
    with torch.inference_mode():
        enc = m.model.encoder(f).last_hidden_state
        logits = m(encoder_outputs=(enc,), decoder_input_ids=x).logits[0, 3:]
    mask = logits[:, :eot + 1].argmax(-1).tolist()
    ok = [int(p == t) for p, t in zip(mask, toks)]
    agree += sum(ok); total += len(ok)
    for k in ks:
        i, passes = 0, 0
        while i < len(ok):
            run = 0
            while run < k and i + run < len(ok) and ok[i + run]:
                run += 1
            passes += 1
            i += run + 1
        runs[k][0] += len(ok); runs[k][1] += passes
print(json.dumps({"draft": src, "token_agreement": agree / max(total, 1), "tokens": total,
                  "tokens_per_target_pass": {k: runs[k][0] / max(runs[k][1], 1) for k in ks}}))
