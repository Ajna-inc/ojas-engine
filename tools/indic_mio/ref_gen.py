"""Reference token generation with transformers (bf16, sampling per the model card)."""
import sys, json, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
M = "/media/vinay/Seagate Bac/ojas-models/tts/indic-candidates/indic-mio"
OFF = 151669

def load(device="cuda", dtype=torch.bfloat16):
    tok = AutoTokenizer.from_pretrained(M)
    model = AutoModelForCausalLM.from_pretrained(M, torch_dtype=dtype).to(device).eval()
    return tok, model

def prompt_ids(tok, text):
    p = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
    return tok(p, return_tensors="pt").input_ids

@torch.inference_mode()
def gen(tok, model, text, seed=0, temperature=0.9, top_p=0.9, max_new=1024, greedy=False):
    ids = prompt_ids(tok, text).to(model.device)
    torch.manual_seed(seed)
    kw = dict(do_sample=False) if greedy else dict(do_sample=True, temperature=temperature, top_p=top_p)
    out = model.generate(ids, max_new_tokens=max_new, **kw)
    g = out[0][ids.shape[1]:].tolist()
    return ids[0].tolist(), g

if __name__ == "__main__":
    text = sys.argv[1]; dst = sys.argv[2]; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    tok, model = load()
    p, g = gen(tok, model, text, seed=seed)
    codes = [t - OFF for t in g if OFF <= t < OFF + 12800]
    json.dump({"text": text, "prompt": p, "gen": g, "codes": codes}, open(dst, "w"))
    print(len(p), len(g), len(codes), g[:5], g[-3:], tok.decode(p))
