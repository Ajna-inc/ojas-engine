"""Reference decode of code files: decode_codes.py VOICE.json OUT_DIR CODES.json...  (one wav per file, full-utterance statistics)."""
import json
import os
import sys

import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_codec  # noqa: E402

voice, out = sys.argv[1:3]
m, _ = ref_codec.load()
emb = torch.tensor(json.load(open(voice))).float()
os.makedirs(out, exist_ok=True)
for f in sys.argv[3:]:
    codes = torch.tensor(json.load(open(f))["codes"])
    with torch.inference_mode():
        w = m.decode(global_embedding=emb, content_token_indices=codes).float().numpy()
    sf.write(os.path.join(out, os.path.basename(f)[:-5] + ".wav"), w, 24000, subtype="FLOAT")
