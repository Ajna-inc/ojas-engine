"""Golden data for the Rumik language model: a prompt, the model's greedy continuation of audio
tokens, and for every position of prompt-end..prompt-end+K the logits of the audio-token rows (and
the end token) and the stop predictor's probability, all from one teacher-forced bfloat16 forward
pass of the transformers model (host).
Usage: rumik_golden.py MODEL_DIR OUT.safetensors "PROMPT TEXT" [STEPS] [DEVICE]
The prompt text is the full string after the speaker, e.g. 'Ira: <description="happy"> text'."""
import sys
import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

root, out, text = sys.argv[1:4]
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 32
dev = sys.argv[5] if len(sys.argv) > 5 else "cpu"
tok = AutoTokenizer.from_pretrained(root, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(root, trust_remote_code=True, dtype=torch.bfloat16).eval().to(dev)
c = model.config
lo, end = int(c.first_unit_id), int(c.audio_end_token_id)
rows = end - lo + 1
prompt = f"<text>{text}<audio>"
ids = tok(prompt, return_tensors="pt").input_ids.to(dev)
allowed = model.audio_token_ids(dev)
with torch.inference_mode():
    # greedy continuation with the model's own loop (min_new_tokens 8)
    o = model.generate_audio(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=steps, do_sample=False)
    toks = o[0, ids.shape[1]:]
    full = torch.cat([ids[0], toks[:-1] if int(toks[-1]) == end else toks]).unsqueeze(0)
    r = model(input_ids=full, output_hidden_states=True, return_dict=True)
    n0 = ids.shape[1] - 1
    k = full.shape[1] - n0
    logits = r.logits[0, n0:, lo:lo + rows].float()
    hidden = r.hidden_states[-1][0, n0:]
    stop = torch.sigmoid(model.stop_predictor(hidden).float().squeeze(-1))
print("prompt", ids.shape[1], "generated", toks.shape[0], "positions", k, "ends", int(toks[-1]) == end)
save_file({"ids": ids[0].to(torch.int32).contiguous(), "tokens": toks.to(torch.int32).contiguous(),
           "logits": logits.contiguous().cpu(), "stop": stop.contiguous().cpu(),
           "hidden": hidden.float().contiguous().cpu()}, out)
