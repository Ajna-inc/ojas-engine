# Records, from a stock install used as a black box, how the guidance nodes combine model outputs:
# CFGNorm (after and before the combination) and DualCFGGuider (regular and nested), by running the
# stock guider with a toy model whose output is known in closed form, plus the SDTurboScheduler
# sigmas. The sampler does one step to sigma 0, so the result is the guided denoised value.
# Output: JSON for tests/guidance.rs.
import sys, types, asyncio, json
sys.path.insert(0, "/home/vinay/video/ComfyUI"); OUT = sys.argv[1]; sys.argv = [sys.argv[0]]
from comfy.cli_args import args
args.cpu = True
import torch, nodes, comfy.samplers, comfy.model_sampling as ms, comfy.model_patcher, comfy.conds
asyncio.run(nodes.init_extra_nodes(init_custom_nodes=False, init_api_nodes=False))
M = nodes.NODE_CLASS_MAPPINGS
for n in ("CFGNorm", "DualCFGGuider", "SDTurboScheduler"):
    M[n].hidden = types.SimpleNamespace(unique_id=None, prompt=None, extra_pnginfo=None, dynprompt=None)

class C: sampling_settings = {"shift": 3.0, "multiplier": 1.0}
class Flow(ms.ModelSamplingDiscreteFlow, ms.CONST): pass
class C2: sampling_settings = {"beta_schedule": "linear", "linear_start": 0.00085, "linear_end": 0.012}
class Eps(ms.ModelSamplingDiscrete, ms.EPS): pass

class Fake(torch.nn.Module):
    def __init__(self, sampling):
        super().__init__()
        self.model_sampling = sampling
        self.latent_format = types.SimpleNamespace(); self.manual_cast_dtype = None; self.current_patcher = None
        self.model_config = types.SimpleNamespace(); self.model_type = None; self.device = torch.device("cpu"); self.memory_usage_factor = 1.0
    def apply_model(self, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options={}, **kw):
        c = c_crossattn.mean(dim=(1, 2)).view(-1, 1, 1, 1)
        return toy(x, c, t.view(-1, 1, 1, 1))
    def get_writable_model(self, *a, **k): return self
    def memory_required(self, shape, cond_shapes=None): return 0
    def extra_conds_shapes(self, **kw): return {}
    def extra_conds(self, **kw):
        ca = kw.get("cross_attn", None)
        return {"c_crossattn": comfy.conds.CONDCrossAttn(ca)} if ca is not None else {}
    def get_dtype(self): return torch.float32
    def get_dtype_inference(self): return torch.float32
    def process_latent_in(self, x): return x
    def process_latent_out(self, x): return x

# the denoised value a toy model gives at input xin, context value c, time t (our test repeats this)
def toy(xin, c, t): return xin * 0.3 + c * torch.sin(xin) + 0.1 * t

def patcher(): return comfy.model_patcher.ModelPatcher(Fake(Flow(C())), torch.device("cpu"), torch.device("cpu"), 0)
def cond(v): return [[torch.full((1, 4, 8), float(v)), {"pooled_output": None}]]
def run(guider, x, sigma):
    return guider.sample(torch.zeros_like(x), x, comfy.samplers.sampler_object("euler"), torch.tensor([sigma, 0.0]), seed=1)

def det(shape, f): 
    import math
    n = 1
    for s in shape: n *= s
    return torch.tensor([math.sin(f * k) for k in range(n)], dtype=torch.float32).view(*shape)

cases = []
for shape in [(1, 4, 4, 4), (2, 3, 2, 5)]:
    x = det(shape, 0.7); sigma = 0.8; xin = (1 - sigma) * x
    dens = lambda c: toy(xin, c, sigma)
    for (pos, neg, cfg) in [(0.5, -0.3, 4.0), (0.9, 0.1, 2.5), (-0.4, 0.6, 7.0)]:
        for (st, pre) in [(1.0, False), (0.5, False), (2.0, False), (1.0, True), (0.5, True), (2.0, True), (0.0, False)]:
            mp = patcher()
            out = M["CFGNorm"].execute(model=mp, strength=st, pre_cfg=pre); out = getattr(out, "result", out)[0]
            g = comfy.samplers.CFGGuider(out); g.set_conds(cond(pos), cond(neg)); g.set_cfg(cfg)
            r = run(g, x, sigma)
            cases.append({"kind": "cfgnorm", "shape": list(shape), "x": x.flatten().tolist(), "sigma": sigma, "cfg": cfg, "strength": st, "pre": pre,
                          "cond": ((xin - dens(pos)) / sigma).flatten().tolist(), "uncond": ((xin - dens(neg)) / sigma).flatten().tolist(), "result": r.flatten().tolist()})
    for style in ["regular", "nested"]:
        for (c1, c2, neg, cc, c2n) in [(0.5, 0.2, -0.3, 3.0, 2.0), (0.9, -0.4, 0.1, 1.5, 4.0)]:
            mp = patcher()
            g = M["DualCFGGuider"].execute(model=mp, cond1=cond(c1), cond2=cond(c2), negative=cond(neg), cfg_conds=cc, cfg_cond2_negative=c2n, style=style); g = getattr(g, "result", g)[0]
            r = run(g, x, sigma)
            cases.append({"kind": "dual", "style": style, "shape": list(shape), "x": x.flatten().tolist(), "sigma": sigma, "cfg_conds": cc, "cfg_cond2_negative": c2n,
                          "e1": ((xin - dens(c1)) / sigma).flatten().tolist(), "e2": ((xin - dens(c2)) / sigma).flatten().tolist(), "en": ((xin - dens(neg)) / sigma).flatten().tolist(), "result": r.flatten().tolist()})
# SDTurboScheduler on the discrete epsilon table
turbo = []
mp = comfy.model_patcher.ModelPatcher(Fake(Eps(C2())), torch.device("cpu"), torch.device("cpu"), 0)
for steps in [1, 2, 4, 7, 10]:
    for denoise in [1.0, 0.8, 0.5, 0.2]:
        s = M["SDTurboScheduler"].execute(model=mp, steps=steps, denoise=denoise); s = getattr(s, "result", s)[0]
        turbo.append({"steps": steps, "denoise": denoise, "sigmas": [float(v) for v in s]})
json.dump({"cases": cases, "turbo": turbo}, open(OUT, "w"))
print(len(cases), len(turbo), file=sys.stderr)
