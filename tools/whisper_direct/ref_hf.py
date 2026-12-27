"""PyTorch transformers Whisper (fp16, greedy) over a jobs file of 16 kHz f32 clips, from a Hugging Face checkpoint folder.

    ref_hf.py <checkpoint-dir> <jobs.jsonl> [--mode default|mixedcode] [--runs N]

jobs: {"id", "file", "lang"} (lang "auto" detects it). One JSON line per clip: id, text, tokens (the generated ids, the
end token excluded), language token, and the median seconds of `--runs` timed generate calls (audio features excluded)
and of the feature extraction.
"""
import json
import statistics
import sys
import time

import numpy as np
import torch
from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperTokenizerFast

args = sys.argv[1:]
src, jobs = args[0], args[1]
mode = args[args.index("--mode") + 1] if "--mode" in args else "default"
runs = int(args[args.index("--runs") + 1]) if "--runs" in args else 1
fe = WhisperFeatureExtractor.from_pretrained(src)
tk = WhisperTokenizerFast.from_pretrained(src)
model = WhisperForConditionalGeneration.from_pretrained(src, torch_dtype=torch.float16).to("cuda").eval()
tid = tk.convert_tokens_to_ids
sot, trn, nts, eot = tid("<|startoftranscript|>"), tid("<|transcribe|>"), tid("<|notimestamps|>"), tid("<|endoftext|>")
mc = tid("<|mixedcode|>")
# a tokenizer with its own control strings among the ordinary ids (BuzzASR) disagrees with the model: added_tokens.json agrees with it
import os
if os.path.exists(os.path.join(src, "added_tokens.json")):
    _added = json.load(open(os.path.join(src, "added_tokens.json")))
    tid = lambda t, _f=tid: _added.get(t, _f(t))  # noqa: E731
    sot, trn, nts, eot = tid("<|startoftranscript|>"), tid("<|transcribe|>"), tid("<|notimestamps|>"), tid("<|endoftext|>")


def timed(f):
    ts = []
    for _ in range(runs):
        torch.cuda.synchronize()
        t = time.perf_counter()
        r = f()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return r, statistics.median(ts)


for line in open(jobs):
    if not line.strip():
        continue
    j = json.loads(line)
    a = np.fromfile(j["file"], dtype="<f4")
    t0 = time.perf_counter()
    feats = fe(a, sampling_rate=16000, return_tensors="pt").input_features.to("cuda", torch.float16)
    fe_s = time.perf_counter() - t0
    lang = None if j.get("lang", "auto") == "auto" else tid(f"<|{j['lang']}|>")
    with torch.inference_mode():
        if lang is None:
            dec = torch.tensor([[sot]], device="cuda")
            out = model.generate(input_features=feats, decoder_input_ids=dec, max_new_tokens=1, do_sample=False)
            lang = int(out[0, -1])
        prefix = [sot, lang] + ([mc] if mode == "mixedcode" else []) + [trn, nts]
        dec = torch.tensor([prefix], device="cuda")
        (out, s) = timed(lambda: model.generate(input_features=feats, decoder_input_ids=dec, max_new_tokens=440, do_sample=False,
                                                 num_beams=1, return_timestamps=False, suppress_tokens=model.generation_config.suppress_tokens))
    ids = [int(x) for x in out[0]]
    if ids[:len(prefix)] == prefix:
        ids = ids[len(prefix):]
    ids = [x for x in ids if x not in (sot, lang, trn, nts, mc)]
    ids = [x for x in ids if x != eot]
    print(json.dumps({"id": j["id"], "text": tk.decode(ids, skip_special_tokens=True).strip(), "tokens": ids, "language": lang,
                      "gen_s": s, "feat_s": fe_s, "audio_s": len(a) / 16000}, ensure_ascii=False), flush=True)
