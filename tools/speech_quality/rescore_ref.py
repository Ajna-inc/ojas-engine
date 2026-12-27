"""Recomputes the spectral distances of a model's reference clips (after a change of the distance): `rescore_ref.py MODEL`."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402
import tts_eval as T  # noqa: E402

model = sys.argv[1]
d = lib.CACHE / "ref" / model
recs = json.load(open(d / "records.json"))
T.add_mel(recs, recs, d / "wav", d / "wav", model, [0, 1] if model == "kokoro" else lib.REF_SEEDS)
json.dump(recs, open(d / "records.json", "w"), default=lambda o: None if o != o else str(o))
print(model, len(recs), "reference clips rescored")
