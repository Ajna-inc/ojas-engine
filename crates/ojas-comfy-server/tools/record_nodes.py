# Records, from a stock install used as a black box, the outputs of picture, mask and latent nodes
# on small deterministic inputs. Output: JSON for tests/nodes_image.rs.
import sys, json, math, asyncio
sys.path.insert(0, "/home/vinay/video/ComfyUI"); OUT = sys.argv[1]; sys.argv = [sys.argv[0]]
from comfy.cli_args import args
args.cpu = True
import torch, nodes
torch.set_grad_enabled(False)
asyncio.run(nodes.init_extra_nodes(init_custom_nodes=False, init_api_nodes=False))
M = nodes.NODE_CLASS_MAPPINGS

def det(shape, f=0.37):
    n = 1
    for s in shape: n *= s
    return torch.tensor([math.sin(f * k) * 0.5 + 0.5 for k in range(n)], dtype=torch.float32).view(*shape)

def pack(t): return {"shape": list(t.shape), "data": [round(float(v), 5) for v in t.flatten()]}

def call(name, **kw):
    cls = M[name]
    if hasattr(cls, "execute") and getattr(cls, "FUNCTION", "") == "EXECUTE_NORMALIZED":
        import types
        cls.hidden = types.SimpleNamespace(unique_id=None, prompt=None, extra_pnginfo=None, dynprompt=None, auth_token_comfy_org=None, api_key_comfy_org=None)
        r = cls.execute(**kw)
        r = getattr(r, "result", r)
    else:
        r = getattr(cls(), cls.FUNCTION)(**kw)
    return [x["samples"] if isinstance(x, dict) else x for x in r]

cases = []
def add(node, inputs, **kw):
    ins = {k: (pack(v) if torch.is_tensor(v) else {"samples": pack(v["samples"])} if isinstance(v, dict) else v) for k, v in inputs.items()}
    outs = call(node, **inputs)
    outs = [pack(o) if torch.is_tensor(o) else o for o in outs]
    cases.append({"node": node, "inputs": ins, "outputs": outs})

img = det((1, 6, 8, 3))
for m in ["nearest-exact", "bilinear", "area", "bicubic", "lanczos"]:
    for crop in ["disabled", "center"]:
        for (w, h) in [(7, 5), (16, 12), (5, 5)]:
            add("ImageScale", dict(image=img, upscale_method=m, width=w, height=h, crop=crop))
    for s in [1.5, 0.5]:
        add("ImageScaleBy", dict(image=img, upscale_method=m, scale_by=s))
    if m in ("bilinear", "area", "lanczos"):
        add("ImageScaleToTotalPixels", dict(image=det((1, 12, 16, 3)), upscale_method=m, megapixels=0.01, resolution_steps=8))
add("ImageScale", dict(image=img, upscale_method="bilinear", width=0, height=12, crop="disabled"))
add("ImageInvert", dict(image=img))
add("ImageBatch", dict(image1=img, image2=det((2, 6, 8, 3), 0.11)))
add("ImageBatch", dict(image1=img, image2=det((1, 9, 5, 3), 0.11)))
b3 = det((3, 4, 4, 3))
add("ImageFromBatch", dict(image=b3, batch_index=1, length=2))
add("ImageFromBatch", dict(image=b3, batch_index=9, length=5))
pad = det((1, 24, 32, 3), 0.21)
add("ImagePadForOutpaint", dict(image=pad, left=8, top=0, right=16, bottom=8, feathering=0))
add("ImagePadForOutpaint", dict(image=pad, left=8, top=8, right=0, bottom=16, feathering=5))
add("ImageToMask", dict(image=img, channel="red"))
add("ImageToMask", dict(image=img, channel="blue"))
mk = (det((1, 10, 10), 0.9) > 0.8).float()
add("MaskToImage", dict(mask=mk))
for e in [2, -1, 1, -3]:
    for t in [True, False]:
        add("GrowMask", dict(mask=mk, expand=e, tapered_corners=t))
lat = det((1, 4, 6, 8), 0.5) * 2 - 1
for m in ["nearest-exact", "bilinear", "area", "bicubic"]:
    for crop in ["disabled", "center"]:
        add("LatentUpscale", dict(samples={"samples": lat}, upscale_method=m, width=96, height=64, crop=crop))
        add("LatentUpscale", dict(samples={"samples": lat}, upscale_method=m, width=48, height=96, crop=crop))
    add("LatentUpscaleBy", dict(samples={"samples": lat}, upscale_method=m, scale_by=1.5))
    add("LatentUpscaleBy", dict(samples={"samples": lat}, upscale_method=m, scale_by=0.5))
add("EmptyLatentImage", dict(width=64, height=48, batch_size=2))
add("EmptySD3LatentImage", dict(width=64, height=48, batch_size=2))
add("EmptyFlux2LatentImage", dict(width=64, height=48, batch_size=2))
add("EmptyHunyuanLatentVideo", dict(width=64, height=48, length=9, batch_size=1))
add("GetImageSize", dict(image=img))
json.dump(cases, open(OUT, "w"))
print(len(cases))
