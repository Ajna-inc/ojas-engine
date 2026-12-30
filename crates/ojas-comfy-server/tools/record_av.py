# Records, from a stock install used as a black box (node classes called with small inputs), what the
# LTX audio-video glue nodes do: the shifted schedule, joining and splitting of the two latents, the
# empty audio latent. Output: JSON for tests/av.rs.
import sys, types, asyncio, json
sys.path.insert(0, "/home/vinay/video/ComfyUI"); OUT = sys.argv[1]; sys.argv = [sys.argv[0]]
from comfy.cli_args import args
args.cpu = True
import torch, nodes
asyncio.run(nodes.init_extra_nodes(init_custom_nodes=False, init_api_nodes=False))
M = nodes.NODE_CLASS_MAPPINGS
def call(n, **kw):
    c = M[n]; c.hidden = types.SimpleNamespace(unique_id=None, prompt=None, extra_pnginfo=None, dynprompt=None)
    r = c.execute(**kw); return getattr(r, "result", r)
out = {"sched": [], "empty": []}
for shape in [(1, 128, 5, 4, 6), (1, 128, 13, 16, 24), (2, 128, 3, 8, 8), (1, 128, 25, 32, 48)]:
    lat = {"samples": torch.zeros(*shape)}
    for (steps, mx, base, stretch, term) in [(20, 2.05, 0.95, True, 0.1), (8, 3.0, 0.5, False, 0.2), (30, 2.05, 0.95, True, 0.1), (4, 1.0, 1.0, True, 0.5), (12, 2.5, 0.8, False, 0.1)]:
        r = call("LTXVScheduler", steps=steps, max_shift=mx, base_shift=base, stretch=stretch, terminal=term, latent=lat)
        out["sched"].append({"shape": list(shape), "steps": steps, "max_shift": mx, "base_shift": base, "stretch": stretch, "terminal": term, "sigmas": [float(v) for v in r[0]]})
class Fsm:
    latent_frequency_bins = 16
    def num_of_latents_from_frames(self, f, fps): out["empty"].append({"frames": f, "fps": float(fps)}); return 37
class Vae:
    latent_channels = 8; sample_rate = 16000
    first_stage_model = Fsm()
for (fr, fps, b) in [(97, 24, 1), (25, 25, 3)]:
    r = call("LTXVEmptyLatentAudio", frames_number=fr, frame_rate=fps, batch_size=b, audio_vae=Vae())[0]
    out["empty"][-1].update({"batch": b, "shape": list(r["samples"].shape), "keys": sorted(r)})
json.dump(out, open(OUT, "w"))
