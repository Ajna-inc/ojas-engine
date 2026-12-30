# Records, from a stock install used as a black box, the outputs of the picture, mask, text and number
# nodes added for the standalone app, on small deterministic inputs. Inputs are named the way the API
# prompt names them (dynamic inputs as `group.name`). Output: JSON for tests/nodes_extra.rs.
import sys, json, math, asyncio, types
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

def pack(t, kind=None, summarise=False):
    if summarise and t.numel() > 20000:  # a big output: its shape, its sum and every 97th value
        flat = t.flatten()
        return {"shape": list(t.shape), "summary": True, "sum": float(flat.double().sum()), "sample": [round(float(v), 5) for v in flat[::97]]}
    d = {"shape": list(t.shape), "data": [round(float(v), 5) for v in t.flatten()]}
    if kind: d["kind"] = kind
    return d

def group(inputs, prefix):
    return {k[len(prefix) + 1:]: v for k, v in inputs.items() if k.startswith(prefix + ".")}

def call(name, inputs):
    cls = M[name]
    kw = {k: v for k, v in inputs.items() if "." not in k}
    if name == "BatchImagesNode":
        kw["images"] = group(inputs, "images")
    elif name == "ResizeImageMaskNode":
        kw["resize_type"] = dict(resize_type=inputs["resize_type"], **group(inputs, "resize_type"))
    elif name == "ComfyMathExpression":
        kw["values"] = group(inputs, "values")
    if hasattr(cls, "execute"):
        cls.hidden = types.SimpleNamespace(unique_id=None, prompt=None, extra_pnginfo=None, dynprompt=None, auth_token_comfy_org=None, api_key_comfy_org=None)
        r = cls.execute(**kw); r = getattr(r, "result", r)
    else:
        r = getattr(cls(), cls.FUNCTION)(**kw)
    return list(r)

cases = []
def add(node, inputs, kinds=None):
    kinds = kinds or {}
    ins = {k: (pack(v, kinds.get(k)) if torch.is_tensor(v) else v) for k, v in inputs.items()}
    outs = call(node, inputs)
    outs = [pack(o, summarise=True) if torch.is_tensor(o) else {"samples": pack(o["samples"], summarise=True)} if isinstance(o, dict) and "samples" in o else o for o in outs]
    cases.append({"node": node, "inputs": ins, "outputs": outs})

img = det((1, 6, 8, 3)); mask = det((2, 6, 8), 0.21)
add("InvertMask", dict(mask=det((1, 5, 5))), {"mask": "mask"})
for c in [0, 16711680, 255, 1193046]:
    add("EmptyImage", dict(width=5, height=3, batch_size=2, color=c))
for m in ["bilinear", "area", "lanczos", "nearest-exact", "bicubic"]:
    add("ImageScaleToMaxDimension", dict(image=img, upscale_method=m, largest_size=16))
    add("ImageScaleToMaxDimension", dict(image=det((1, 9, 5, 3)), upscale_method=m, largest_size=12))
types_ = [("scale dimensions", {"resize_type.width": 16, "resize_type.height": 9, "resize_type.crop": "center"}),
          ("scale dimensions", {"resize_type.width": 16, "resize_type.height": 0, "resize_type.crop": "disabled"}),
          ("scale dimensions", {"resize_type.width": 0, "resize_type.height": 9, "resize_type.crop": "center"}),
          ("scale by multiplier", {"resize_type.multiplier": 1.5}),
          ("scale longer dimension", {"resize_type.longer_size": 20}),
          ("scale shorter dimension", {"resize_type.shorter_size": 9}),
          ("scale width", {"resize_type.width": 12}),
          ("scale height", {"resize_type.height": 9}),
          ("scale total pixels", {"resize_type.megapixels": 0.0001}),
          ("scale to multiple", {"resize_type.multiple": 4}),
          ("stretch to multiple", {"resize_type.multiple": 4})]
for rt, extra in types_:
    for m in ["bilinear", "lanczos", "area"]:
        add("ResizeImageMaskNode", dict(input=img, resize_type=rt, scale_method=m, **extra), {"input": "image"})
    add("ResizeImageMaskNode", dict(input=mask, resize_type=rt, scale_method="bilinear", **extra), {"input": "mask"})
add("BatchImagesNode", {"images.image0": img, "images.image1": det((2, 6, 8), 0.2).unsqueeze(-1).repeat(1, 1, 1, 3)})
add("BatchImagesNode", {"images.image0": img, "images.image1": det((1, 9, 5, 3), 0.2), "images.image2": det((1, 6, 8, 3), 0.9)})
add("JoinImageWithAlpha", dict(image=img, alpha=det((1, 6, 8))), {"alpha": "mask"})
add("JoinImageWithAlpha", dict(image=det((2, 6, 8, 3)), alpha=det((1, 3, 4), 0.5)), {"alpha": "mask"})
for hw in [(100, 130), (130, 100), (64, 64), (200, 100), (100, 200), (90, 160), (160, 90), (120, 150)]:
    add("FluxKontextImageScale", dict(image=det((1, *hw, 3), 0.01)))
for m in ["bilinear", "area", "lanczos"]:
    for pc in ["white", "black"]:
        add("ResizeAndPadImage", dict(image=img, target_width=12, target_height=12, interpolation=m, padding_color=pc))
        add("ResizeAndPadImage", dict(image=det((1, 9, 5, 3)), target_width=14, target_height=8, interpolation=m, padding_color=pc))
for d in ["right", "down", "left", "up"]:
    for match in [True, False]:
        for sp in [0, 2]:
            add("ImageStitch", dict(image1=img, image2=det((1, 9, 5, 3), 0.3), direction=d, match_image_size=match, spacing_width=sp, spacing_color="red"))
add("ImageStitch", dict(image1=img, direction="right", match_image_size=True, spacing_width=0, spacing_color="white"))
# an image with a bright square on dark ground for the edge detector
sq = torch.zeros(1, 24, 24, 3); sq[:, 6:18, 6:18, :] = 0.9
ramp = torch.linspace(0, 1, 24).view(1, 1, 24, 1).repeat(1, 24, 1, 3)
for im in [sq, ramp, det((1, 20, 20, 3), 0.8)]:
    for lo, hi in [(0.1, 0.3), (0.4, 0.8), (0.2, 0.5)]:
        add("Canny", dict(image=im, low_threshold=lo, high_threshold=hi))
for e, v in [("a + b", {"a": 1, "b": 2}), ("a > 2048", {"a": 3000}), ("a / b", {"a": 7, "b": 2}), ("a // b", {"a": 7, "b": 2}), ("max(a,b)*2", {"a": 1.5, "b": 2}), ("a % 3", {"a": 8}), ("a ** 2", {"a": 3}),
             ("round(a)", {"a": 2.5}), ("round(a)", {"a": 3.5}), ("sqrt(a)", {"a": 16}), ("a and b", {"a": True, "b": False}), ("-a", {"a": 2.7}), ("a if b else 5", {"a": 1, "b": 0}), ("floor(a)", {"a": -1.5}), ("a<b", {"a": 1, "b": 2}), ("1e3", {"a": 1}),
             ("-7 % 3", {"a": 1}), ("2 ** 3 ** 2", {"a": 1}), ("-a ** 2", {"a": 3}), ("min(a, b, 4) + abs(-2)", {"a": 9, "b": 5}), ("not a", {"a": 0}), ("a or b", {"a": 0, "b": 6}), ("ceil(a / 3)", {"a": 10}), ("int(a)", {"a": -2.7}), ("a & -8", {"a": 1023}), ("a | 5", {"a": 8}), ("a ^ 3", {"a": 6}), ("a << 2", {"a": 5}), ("a >> 1", {"a": 9}), ("(a + 7) & -8", {"a": 100}), ("a & 7 == 0", {"a": 16}), ("1 + 2 << 3", {"a": 1}), ("a + b & 6", {"a": 3, "b": 4})]:
    add("ComfyMathExpression", {"expression": e, **{"values." + k: x for k, x in v.items()}})
for ar in ["1:1 (Square)", "2:3 (Portrait Photo)", "3:2 (Photo)", "3:4 (Portrait Standard)", "4:3 (Standard)", "9:16 (Portrait Widescreen)", "16:9 (Widescreen)", "21:9 (Ultrawide)"]:
    for mp, mu in [(1.0, 8), (2.0, 16), (0.5, 64), (0.3, 8)]:
        add("ResolutionSelector", dict(aspect_ratio=ar, megapixels=mp, multiple=mu))
for v in [3, 2.7, "5", True, "3.9", -2.5, 0]:
    add("ComfyNumberConvert", dict(value=v))
add("StringConcatenate", dict(string_a="a", string_b="b", delimiter="-"))
add("StringConcatenate", dict(string_a="a", string_b="b", delimiter=""))
add("StringReplace", dict(string="the cat sat", find="at", replace="og"))
add("StringReplace", dict(string="abc", find="", replace="x"))
for s, a, b in [("hello", 1, 3), ("hello", -3, 100), ("hello", 4, 2), ("héllo", 1, 2), ("hello", 0, 0), ("hello", -100, 2)]:
    add("StringSubstring", dict(string=s, start=a, end=b))
add("StringLength", dict(string="héllo"))
for mode in ["Both", "Left", "Right"]:
    add("StringTrim", dict(string="  hi there \n", mode=mode))
for cs in [True, False]:
    add("StringContains", dict(string="Hello World", substring="WORLD", case_sensitive=cs))
    for mode in ["Starts With", "Ends With", "Equal"]:
        add("StringCompare", dict(string_a="Hello", string_b="hello", mode=mode, case_sensitive=cs))
        add("StringCompare", dict(string_a="Hello", string_b="He", mode=mode, case_sensitive=cs))
add("JsonExtractString", dict(json_string='{"a": "x", "b": 3}', key="a"))
add("JsonExtractString", dict(json_string='{"a": "x", "b": 3}', key="b"))
for w_, h_, l_, b_ in [(848, 480, 33, 2), (64, 64, 9, 1), (128, 96, 1, 1)]:
    add("EmptyHunyuanVideo15Latent", dict(width=w_, height=h_, length=l_, batch_size=b_))
    add("EmptyLTXVLatentVideo", dict(width=w_, height=h_, length=l_, batch_size=b_))
add("EmptyChromaRadianceLatentImage", dict(width=64, height=48, batch_size=2))
json.dump(cases, open(OUT, "w"))
print(len(cases), "cases", file=sys.stderr)
