# Records, from a stock install used as a black box, the sigmas of each scheduler and the
# trajectory of each sampler on a toy denoiser. Output: JSON for the Rust tests.
import json, sys, math, torch
sys.argv = [sys.argv[0], sys.argv[1], "--cpu"] if False else sys.argv
sys.path.insert(0, "/home/vinay/video/ComfyUI"); OUT=sys.argv[1]; sys.argv=[sys.argv[0]]
from comfy.cli_args import args
args.cpu = True
import comfy.samplers, comfy.model_sampling as ms
import comfy.k_diffusion.sampling as ks

torch.set_grad_enabled(False)
out = {"schedules": [], "runs": []}

class Cfg: pass
def flow_ms(shift):
    class C: sampling_settings = {"shift": shift, "multiplier": 1.0}
    class M(ms.ModelSamplingDiscreteFlow, ms.CONST): pass
    m = M(C()); return m
def eps_ms():
    class C: sampling_settings = {"beta_schedule":"linear","linear_start":0.00085,"linear_end":0.012}
    class M(ms.ModelSamplingDiscrete, ms.EPS): pass
    return M(C())

for kind, mk in [("flow3", lambda: flow_ms(3.0)), ("flow1.73", lambda: flow_ms(1.73)), ("eps", eps_ms)]:
    m = mk()
    for sch in ["simple","normal","karras","exponential","beta","sgm_uniform"]:
        for steps in [4, 9, 20]:
            try:
                s = comfy.samplers.calculate_sigmas(m, sch, steps)
            except Exception as e:
                print("skip", kind, sch, steps, e); continue
            out["schedules"].append({"model": kind, "scheduler": sch, "steps": steps, "sigmas": [float(v) for v in s]})

class Inner:
    def __init__(self, m): self.model_sampling = m
class Wrap:
    def __init__(self, m): self.inner_model = Inner(m)
    def __call__(self, x, sigma, **kw):
        s = sigma.view(-1,1,1,1)
        return x / (1 + s) + 0.1 * torch.sin(3 * x) + 0.05 * s
    def __getattr__(self, n):
        raise AttributeError(n)

def toy(x, sigma, **kw):
    s = sigma.view(-1,1,1,1)
    return x / (1 + s) + 0.1 * torch.sin(3 * x) + 0.05 * s

class Model:
    def __init__(self, m):
        mp = type("P", (), {"get_model_object": lambda self, n: m})()
        base = type("B", (), {"model_sampling": m, "model_patcher": mp})()
        self.inner_model = type("I", (), {"model_sampling": m, "model_patcher": mp, "inner_model": base})()
        self.model_sampling = m
    def __call__(self, x, sigma, **kw): return toy(x, sigma)

for kind, m, shift in [("flow", flow_ms(3.0), 3.0), ("eps", eps_ms(), 0.0)]:
  for samp in ["euler","euler_ancestral","dpmpp_2m","heun","res_multistep","dpmpp_2m_sde","uni_pc","uni_pc_bh2","lcm","gradient_estimation","er_sde"]:
      for sch, steps in [("simple", 9), ("karras", 6), ("beta", 8)]:
          sig = comfy.samplers.calculate_sigmas(m, sch, steps)
          n = 256
          x0 = torch.tensor([math.sin(0.37 * k) for k in range(n)], dtype=torch.float32).view(1,16,4,4) * sig[0]
          traj = []
          sig0 = sig.clone()
          def cb(d): traj.append([float(v) for v in d["x"].flatten()])
          if samp.startswith("uni_pc"):
              import comfy.extra_samplers.uni_pc as upc
              fn = upc.sample_unipc if samp == "uni_pc" else upc.sample_unipc_bh2
          else:
              fn = getattr(ks, "sample_" + samp)
          extra = {"seed": 1234}
          kw = {}
          if samp == "er_sde":
              kw["noise_sampler"] = ks.default_noise_sampler(x0, seed=1234)
          if samp == "dpmpp_2m_sde":
              # the stock default is a Brownian tree; ours draws from the generator, so give the stock the same
              kw["noise_sampler"] = ks.default_noise_sampler(x0, seed=1234)
          torch.manual_seed(0)
          try:
              res = fn(Model(m), x0.clone(), sig, extra_args=extra, callback=cb, disable=True, **kw)
          except Exception as e:
              print("fail", samp, e); import traceback; traceback.print_exc(); continue
          out["runs"].append({"sampler": samp, "scheduler": sch, "steps": steps, "model": kind, "shift": shift, "sigmas": [float(v) for v in sig0], "x0": [float(v) for v in x0.flatten()], "final": [float(v) for v in res.flatten()], "seed": 1234, "noise_trace": None})
json.dump(out, open(OUT, "w"))
print(len(out["schedules"]), len(out["runs"]))
