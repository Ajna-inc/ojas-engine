# Records, from a stock install used as a black box, what the Qwen2.5-VL picture preprocessing gives
# (patches of 1176 values and the [t, h, w] grid) for small pictures. Output: JSON for tests/qwenvl.rs.
import sys, json, torch
sys.path.insert(0, "/home/vinay/video/ComfyUI"); OUT = sys.argv[1]; sys.argv = [sys.argv[0]]
from comfy.cli_args import args
args.cpu = True
import comfy.text_encoders.qwen_vl as q
torch.manual_seed(0)
cases = []
for (h, w, mn, mx) in [(56, 56, 3136, 12845056), (84, 112, 3136, 12845056), (70, 100, 3136, 12845056), (30, 41, 3136, 12845056), (120, 90, 3136, 5000)]:
    img = torch.rand(1, h, w, 3)
    out = q.process_qwen2vl_images(img, min_pixels=mn, max_pixels=mx)
    patches, grid = out[0], out[1]
    cases.append({"h": h, "w": w, "min_pixels": mn, "max_pixels": mx, "image": [float(v) for v in img.flatten()],
                  "grid": [int(v) for v in (grid.flatten() if torch.is_tensor(grid) else grid)], "shape": list(patches.shape), "patches": [float(v) for v in patches.flatten()]})
json.dump(cases, open(OUT, "w"))
print(len(cases), file=sys.stderr)
