"""Golden for the card's Qwen3 language model: teacher-forced logits of the head rows (end token, then
the audio units) at every position of a greedy run, and the greedy tokens. Writes a safetensors file.

    lm_golden.py OUT.safetensors "text" [steps]
"""
import sys, torch, numpy as np
from safetensors.numpy import save_file
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import ref_gen
LO, HI = 151645, 151669 + 12800

out, text = sys.argv[1], sys.argv[2]
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 48
tok, model = ref_gen.load()
ids = ref_gen.prompt_ids(tok, text).to("cuda")
with torch.inference_mode():
    g = model.generate(ids, max_new_tokens=steps, do_sample=False)
    toks = g[0, ids.shape[1]:]
    full = g[:, :-1] if g.shape[1] > ids.shape[1] else g
    lg = model(full).logits[0].float()
    pos = lg[ids.shape[1] - 1:, LO:HI]            # logits that choose generated token j
    save_file({"ids": ids[0].cpu().numpy().astype(np.int32), "tokens": toks.cpu().numpy().astype(np.int32),
               "logits": pos.cpu().numpy().astype(np.float32)}, out)
print(ids.shape, toks.shape, pos.shape, toks[:6].tolist())
