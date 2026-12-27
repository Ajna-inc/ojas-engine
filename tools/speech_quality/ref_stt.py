"""PyTorch Whisper large-v3-turbo (the openai-whisper package, fp16, greedy) over a jobs file of 16 kHz f32 clips.

    ref_stt.py <jobs.jsonl>        jobs: {"id", "file", "lang"}  ->  one JSON line per clip: id, text, language, segments
"""
import json
import sys

import numpy as np
import whisper

m = whisper.load_model("large-v3-turbo", device="cuda", download_root="/media/vinay/Seagate Bac/ojas-models/stt/openai-whisper")
for line in open(sys.argv[1]):
    if not line.strip():
        continue
    j = json.loads(line)
    a = np.fromfile(j["file"], dtype="<f4")
    lang = None if j.get("lang", "auto") == "auto" else j["lang"]
    r = m.transcribe(a, language=lang, fp16=True, temperature=0.0, condition_on_previous_text=False, verbose=None)
    print(json.dumps({"id": j["id"], "text": r["text"].strip(), "language": r["language"],
                      "segments": [{"start": s["start"], "end": s["end"], "text": s["text"]} for s in r["segments"]]}, ensure_ascii=False), flush=True)
