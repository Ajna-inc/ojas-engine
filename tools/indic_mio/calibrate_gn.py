"""Pooled group-norm statistics of the MioCodec wave decoder over generated utterances (voices rotating through
the given vectors): the fixed statistics the streaming decoder uses, written as text (8 layers x [32 means, 32 variances]).

    calibrate_gn.py OUT.txt VOICE.pt... -- CODES.json...
"""
import sys, json, torch
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import ref_codec
out = sys.argv[1]; k = sys.argv.index("--"); voices = [torch.load(v, map_location="cpu").float() for v in sys.argv[2:k]]; files = sys.argv[k + 1:]
m, _ = ref_codec.load()
gns = [g for g in m.modules() if isinstance(g, torch.nn.GroupNorm)]
S = {}
def make(mod, i):
    orig = mod.forward
    def fwd(x):
        B, C, T = x.shape; xg = x.reshape(B, mod.num_groups, -1)
        S.setdefault(i, []).append((xg.mean(-1).flatten(), xg.var(-1, unbiased=False).flatten(), T))
        return orig(x)
    return fwd
for i, g in enumerate(gns): g.forward = make(g, i)
for n, f in enumerate(files):
    c = torch.tensor(json.load(open(f))["codes"])
    with torch.inference_mode(): m.decode(global_embedding=voices[n % len(voices)], content_token_indices=c)
lines = []
for i in sorted(S):
    tw = sum(t for _, _, t in S[i]); mu = sum(a * t for a, _, t in S[i]) / tw
    ex2 = sum((v + a * a) * t for a, v, t in S[i]) / tw
    lines.append(" ".join(f"{x:.9g}" for x in mu.tolist()) + "\n" + " ".join(f"{x:.9g}" for x in (ex2 - mu * mu).tolist()))
open(out, "w").write("\n".join(lines) + "\n")
print(len(lines), "layers from", len(files), "utterances")
