# Indic-Mio with transformers (the model card's own code: generate in bfloat16, the codec's decode on the same card),
# timed warm on the texts given: tokens per second, real-time factor, first sound (the whole clip: no streaming), memory.
import json, pathlib, statistics, sys, time
import torch
T0 = time.time()
from transformers import AutoModelForCausalLM, AutoTokenizer
here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "indic_mio"))
import ref_codec
M = "/media/vinay/Seagate Bac/ojas-models/tts/indic-candidates/indic-mio"
tok = AutoTokenizer.from_pretrained(M)
model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16).eval().cuda()
codec, _ = ref_codec.load("cuda")
voice = torch.tensor(json.load(open(here.parent.parent / "crates" / "ojas-cpu" / "src" / "miocodec_voices.json"))["sample1"]).cuda()
print(f"load {time.time() - T0:.1f} s, vram {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)
OFF = 151669

def speak(text, seed=1):
    p = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
    x = tok(p, return_tensors="pt").input_ids.cuda()
    torch.manual_seed(seed)
    t = time.time()
    with torch.no_grad():
        o = model.generate(x, max_new_tokens=1024, do_sample=True, temperature=0.9, top_p=0.9)
    torch.cuda.synchronize(); tg = time.time() - t
    g = o[0][x.shape[1]:].tolist()
    c = torch.tensor([v - OFF for v in g if OFF <= v < OFF + 12800]).cuda()
    with torch.no_grad():
        w = codec.decode(global_embedding=voice, content_token_indices=c)
    torch.cuda.synchronize()
    return w.numel() / 24000, len(g), tg

for text in sys.argv[1:]:
    t1 = time.time(); sec, n, _ = speak(text); first = time.time() - t1
    ts, secs, ns, gs = [], [], [], []
    for _ in range(3):
        t1 = time.time(); s, n, tg = speak(text); ts.append(time.time() - t1); secs.append(s); ns.append(n); gs.append(tg)
    m = statistics.median(ts); s = statistics.median(secs); n = statistics.median(ns)
    print(f"'{text[:24]}': first call {first:.2f}s; warm median {m:.2f}s for {s:.2f}s audio = {s / m:.2f}x real time, {n / statistics.median(gs):.0f} tokens/s in generate (whole clip then decode: first sound after {m:.2f}s); vram peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)
