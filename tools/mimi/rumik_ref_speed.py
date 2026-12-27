"""Speed of the transformers pipeline for Rumik-OSS-1 (bfloat16, `generate_audio` plus the bundled Mimi decoder),
for the table next to the engine's. One fixed prompt, a few warm repetitions at the model card's sampling settings.
Usage: rumik_ref_speed.py MODEL_DIR [REPEATS]"""
import json
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, MimiModel

root = sys.argv[1]
reps = int(sys.argv[2]) if len(sys.argv) > 2 else 3
TEXT = "नमस्ते, आज आपका दिन कैसा रहा? मौसम बहुत अच्छा है।"
t0 = time.time()
tok = AutoTokenizer.from_pretrained(root, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(root, trust_remote_code=True, dtype=torch.bfloat16).eval().cuda()
mimi = MimiModel.from_pretrained(f"{root}/codec", dtype=torch.bfloat16).eval().cuda()
torch.cuda.synchronize()
load = time.time() - t0
ids = tok(f"<text>Ira: {TEXT}<audio>", return_tensors="pt").to("cuda")
rows = []
for r in range(reps + 1):
    torch.manual_seed(1)
    torch.cuda.synchronize()
    t = time.time()
    with torch.inference_mode():
        o = model.generate_audio(**ids, max_new_tokens=2048, min_new_tokens=8, temperature=0.8, top_k=30, do_sample=True)
    torch.cuda.synchronize()
    t_lm = time.time() - t
    toks = o[0].tolist()[ids.input_ids.shape[1]:]
    with torch.inference_mode():
        a = mimi.decode(model.audio_tokens_to_codes(toks).cuda()).audio_values[0, 0]
    torch.cuda.synchronize()
    total = time.time() - t
    rows.append((total, t_lm, len(toks), a.numel() / 24000))
warm = sorted(rows[1:])[len(rows[1:]) // 2]
print(json.dumps({"load_s": load, "total_s": warm[0], "lm_s": warm[1], "tokens": warm[2], "audio_s": warm[3], "rtf": warm[3] / warm[0],
                  "tokens_per_s": warm[2] / warm[1], "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9}))
