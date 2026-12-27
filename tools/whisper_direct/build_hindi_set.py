"""The Hindi / Hinglish clip set of the direct-load comparison: the gate's Hindi and Hinglish sentences as the Veena
reference voice speaks them (two seeds), clean and as a telephone call. Synthetic speech is weak evidence for a speech
recogniser; the set has no recorded Hindi.

    build_hindi_set.py <out-dir>      -> <out-dir>/clips/*.f32 and <out-dir>/jobs.jsonl
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "speech_quality"))
import lib  # noqa: E402
import metrics as M  # noqa: E402
import stt_eval  # noqa: E402

out = Path(sys.argv[1])
(out / "clips").mkdir(parents=True, exist_ok=True)
rows = [r for r in lib.corpus() if r["id"].startswith(("hi", "hinglish"))]
jobs = []
for r in rows:
    for seed in (1, 2):
        src = lib.CACHE / "ref" / "veena" / "wav" / f"{r['id']}_s{seed}.wav"
        if not src.exists():
            continue
        a, sr = lib.read_wav(src)
        a16 = np.asarray(M.resample(a, sr, 16000))
        for kind, x in (("clean", a16), ("phone", stt_eval.phone(a16, (hash(r["id"]) + seed) % 1000))):
            f = out / "clips" / f"{r['id']}_s{seed}_{kind}.f32"
            np.asarray(x, "<f4").tofile(f)
            jobs.append({"id": f.stem, "file": str(f), "lang": "hi", "text": r["text"], "set": "hinglish" if r["id"].startswith("hinglish") else "hindi",
                         "kind": kind, "audio_s": len(a16) / 16000})
with open(out / "jobs.jsonl", "w") as fh:
    for j in jobs:
        fh.write(json.dumps(j, ensure_ascii=False) + "\n")
print(len(jobs), "clips", sum(j["audio_s"] for j in jobs), "s")
