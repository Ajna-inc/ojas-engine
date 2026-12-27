"""Run a Whisper checkpoint folder through the engine and through PyTorch transformers on the Hindi/Hinglish set, and score both.

    compare.py <checkpoint-dir> <name> <out-dir> [--mode default|mixedcode] [--skip-ref] [--skip-engine] [--env K=V ...]

Reads <out-dir>/jobs.jsonl (build_hindi_set.py). Writes <out-dir>/<name>.engine.jsonl, <name>.ref.jsonl and <name>.score.json.
The engine is the whisper_gate example (path in OJAS_WHISPER_GATE); the reference is ref_hf.py. Errors are character and
word error rates of the normalised text against the sentence that was spoken, per set (hindi, hinglish) and clip kind
(clean, phone), plus how many clips the engine and the reference transcribe with the same tokens and with the same words.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "speech_quality"))
import metrics as M  # noqa: E402

PY = os.environ.get("OJAS_SPEECH_PY", str(Path.home() / "ajna-cs" / "tts-venv" / "bin" / "python"))
GATE = os.environ.get("OJAS_WHISPER_GATE", str(Path.home() / "ajna-cs" / "whisper-direct-target" / "release" / "examples" / "whisper_gate"))


def run(cmd, out, env=None):
    e = dict(os.environ)
    e.update(env or {})
    with open(out, "w") as fh:
        subprocess.run(["flock", "-s", "/tmp/ojas-gpu.lock", "flock", "/tmp/ojas-hdd.lock"] + cmd, stdout=fh, check=True, env=e)


def main():
    a = sys.argv[1:]
    src, name, out = a[0], a[1], Path(a[2])
    mode = a[a.index("--mode") + 1] if "--mode" in a else "default"
    env = dict(x.split("=", 1) for x in a[a.index("--env") + 1:]) if "--env" in a else {}
    jobs = [json.loads(l) for l in open(out / "jobs.jsonl")]
    for j in jobs:
        # a sentence spoken in Roman script cannot be scored against Devanagari output; only the code-mixed ones can
        deva = any("\u0900" <= c <= "\u097f" for c in j["text"])
        j["set"] = "hindi" if j["set"] == "hindi" else ("hinglish-mixed" if deva else "hinglish-roman")
    eng, ref = out / f"{name}.engine.jsonl", out / f"{name}.ref.jsonl"
    if "--skip-engine" not in a:
        run([GATE, src, *[j["file"] for j in jobs], "--lang", "hi", "--runs", "1"] + (["--mixed"] if mode == "mixedcode" else []), eng, env)
    if "--skip-ref" not in a:
        run([PY, str(HERE / "ref_hf.py"), src, str(out / "jobs.jsonl"), "--mode", mode, "--runs", "1"], ref, {"HF_HUB_OFFLINE": "1"})
    ours = {Path(r["file"]).stem: r for r in map(json.loads, (l for l in open(eng) if l.startswith("{"))) if r.get("backend") == "cuda"}
    theirs = {r["id"]: r for r in map(json.loads, (l for l in open(ref) if l.startswith("{")))} if ref.exists() else {}
    rows = {}
    for j in jobs:
        o, r = ours.get(j["id"]), theirs.get(j["id"])
        if not o:
            continue
        for key in (f"{j['set']}/{j['kind']}", f"{j['set']}/all"):
            d = rows.setdefault(key, {"n": 0, "cer_e": 0, "cer_n": 0, "wer_e": 0, "wer_n": 0, "ref_cer_e": 0, "ref_cer_n": 0, "ref_wer_e": 0, "ref_wer_n": 0,
                                      "same_tokens": 0, "same_words": 0, "vs_ref_n": 0, "ms": 0.0, "audio_s": 0.0})
            t, h = M.normalise(j["text"], "hi"), M.normalise(o["text"], "hi")
            e, n = M.cer(t, h); d["cer_e"] += e; d["cer_n"] += n
            e, n = M.wer(t, h); d["wer_e"] += e; d["wer_n"] += n
            d["n"] += 1; d["ms"] += o["ms"]; d["audio_s"] += o["audio_s"]
            if r:
                hr = M.normalise(r["text"], "hi")
                e, n = M.cer(t, hr); d["ref_cer_e"] += e; d["ref_cer_n"] += n
                e, n = M.wer(t, hr); d["ref_wer_e"] += e; d["ref_wer_n"] += n
                d["vs_ref_n"] += 1
                d["same_tokens"] += int(o["tokens"] == r["tokens"]); d["same_words"] += int(h == hr)
    score = {k: {"clips": d["n"], "cer": d["cer_e"] / max(d["cer_n"], 1), "wer": d["wer_e"] / max(d["wer_n"], 1),
                 "ref_cer": d["ref_cer_e"] / max(d["ref_cer_n"], 1) if d["vs_ref_n"] else None,
                 "ref_wer": d["ref_wer_e"] / max(d["ref_wer_n"], 1) if d["vs_ref_n"] else None,
                 "same_tokens": d["same_tokens"], "same_words": d["same_words"], "compared": d["vs_ref_n"],
                 "ms_per_clip": d["ms"] / d["n"], "rtf": d["ms"] / 1000 / d["audio_s"]} for k, d in rows.items()}
    json.dump({"model": name, "mode": mode, "env": env, "score": score}, open(out / f"{name}.score.json", "w"), indent=1, ensure_ascii=False)
    for k, v in sorted(score.items()):
        rr = "" if v["ref_cer"] is None else f"  PyTorch: CER {100 * v['ref_cer']:.2f} WER {100 * v['ref_wer']:.2f}  same tokens {v['same_tokens']}/{v['compared']} same words {v['same_words']}/{v['compared']}"
        print(f"{name:<22} {k:<16} n={v['clips']:<3} engine: CER {100 * v['cer']:.2f} WER {100 * v['wer']:.2f}{rr}")


main()
