"""The Whisper part of the gate: the engine's large-v3-turbo against PyTorch's (fp16, greedy) on synthesised clean and
phone-quality clips (English, Hindi, Hinglish), on recorded segments, on silence, noise and music, and on five minutes."""
import json
import zlib
from pathlib import Path

import numpy as np
from scipy import signal

import lib
import metrics as M

CLIPS = lib.CACHE / "stt"
SETTINGS = [
    {"name": "default", "env": {}},
    {"name": "f16-encoder", "env": {"OJAS_STT_F16": "1"}},
    {"name": "f16-cross", "env": {"OJAS_STT_CROSS16": "1"}},
]
REAL = Path.home() / "ajna-cs" / "stt-clips"


def phone(a16, seed):
    """Telephone quality: 8 kHz, 300 to 3400 Hz, noise at 20 dB below the speech, back to 16 kHz."""
    a8 = M.resample(a16, 16000, 8000)
    sos = signal.butter(4, [300, 3400], btype="band", fs=8000, output="sos")
    a8 = signal.sosfilt(sos, a8)
    rng = np.random.default_rng(seed)
    a8 = a8 + rng.normal(0, np.sqrt(np.mean(a8 ** 2)) * 0.1, len(a8))
    return M.resample(a8, 8000, 16000)


def build_clips(refresh=False):
    """The clip set and its jobs file; synthesised speech comes from the reference clips of the TTS gate."""
    CLIPS.mkdir(parents=True, exist_ok=True)
    jf = CLIPS / "clips.json"
    if jf.exists() and not refresh:
        return json.load(open(jf))
    rows = {r["id"]: r for r in lib.corpus()}
    pick = {"kokoro": [f"en{i:02d}" for i in (6, 7, 8, 9, 10, 12, 15, 17, 18, 21, 24, 28)],
            "veena": ["hi04", "hi05", "hi06", "hi07", "hi09", "hi10", "hi14", "hi16", "hinglish00", "hinglish02", "hinglish04", "hinglish07"]}
    clips = []
    for model, ids in pick.items():
        for i in ids:
            src = lib.CACHE / "ref" / model / "wav" / (f"{i}_s0.wav" if model == "kokoro" else f"{i}_s1.wav")
            if not src.exists():
                continue
            a, sr = lib.read_wav(src)
            a16 = np.asarray(M.resample(a, sr, 16000))
            for kind, x in (("clean", a16), ("phone", phone(a16, hash(i) % 1000))):
                f = CLIPS / f"{i}_{kind}.f32"
                np.asarray(x, "<f4").tofile(f)
                clips.append({"id": f"{i}_{kind}", "file": str(f), "lang": lib.asr_lang(rows[i]), "text": rows[i]["text"], "score_lang": lib.score_lang(rows[i]), "kind": kind})
    for n in range(13):
        for p, kind in (("", "real"), ("ph_", "real_phone")):
            f = REAL / f"{p}seg_{n:02d}.f32"
            if f.exists():
                clips.append({"id": f"{p}seg_{n:02d}", "file": str(f), "lang": "auto", "text": None, "kind": kind})
    # stress clips: nothing to say
    rng = np.random.default_rng(3)
    n30 = 16000 * 30
    t = np.arange(n30) / 16000
    pink = np.cumsum(rng.normal(size=n30)); pink = signal.detrend(pink); pink = pink / np.abs(pink).max() * 0.05
    music = sum(0.05 * np.sin(2 * np.pi * f * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.5 * t + k)) for k, f in enumerate([220, 277.2, 329.6, 440, 554.4]))
    for name, x in (("silence", np.zeros(n30)), ("floor_noise", rng.normal(0, 3e-4, n30)), ("white_noise", rng.normal(0, 0.02, n30)), ("pink_noise", pink), ("music", music)):
        f = CLIPS / f"stress_{name}.f32"
        np.asarray(x, "<f4").tofile(f)
        clips.append({"id": f"stress_{name}", "file": str(f), "lang": "auto", "text": None, "kind": "stress"})
    for name in ("cat_30s", "cat_5min"):
        clips.append({"id": name, "file": str(REAL / f"{name}.f32"), "lang": "en", "text": None, "kind": "long", "timestamps": True})
    json.dump(clips, open(jf, "w"), ensure_ascii=False)
    return clips


def reference(clips, refresh=False):
    out = CLIPS / "ref_asr.json"
    if out.exists() and not refresh:
        return json.load(open(out))
    jf = CLIPS / "ref_jobs.jsonl"
    lib.write_jobs(jf, [{"id": c["id"], "file": c["file"], "lang": c["lang"]} for c in clips])
    txt = lib.run(["flock", lib.HDD_LOCK, lib.PY, str(lib.HERE / "ref_stt.py"), str(jf)], env={"HF_HUB_OFFLINE": "1"}, log=CLIPS / "ref_stderr.log")
    res = {r["id"]: r for r in lib.json_lines(txt)}
    json.dump(res, open(out, "w"), ensure_ascii=False)
    return res


def ts_problems(segs, audio_s):
    bad = 0
    last = 0.0
    for s in segs:
        if s["end"] < s["start"] - 1e-3 or s["start"] < last - 0.3 or s["end"] > audio_s + 1.0 or s["start"] < -0.01:
            bad += 1
        last = max(last, s["end"])
    return bad


def score(clips, ref, ours):
    by_kind = {}
    for c in clips:
        r, o = ref.get(c["id"]), ours.get(c["id"])
        if not r or not o:
            continue
        k = c["kind"]
        d = by_kind.setdefault(k, {"n": 0, "ref_e": 0, "ref_n": 0, "txt_e": 0, "txt_n": 0, "ident": 0, "loops": 0, "ts_bad": 0, "words": 0, "ref_words": 0})
        lang = "en" if c["lang"] == "en" or k not in ("real", "real_phone") and c.get("score_lang") == "en" else "hi"
        lang = c.get("score_lang") or ("en" if c["lang"] in ("en", "auto") else "hi")
        e, n = M.score_text(r["text"], o["text"], lang)
        d["n"] += 1; d["ref_e"] += e; d["ref_n"] += n; d["ident"] += int(M.normalise(r["text"], lang) == M.normalise(o["text"], lang))
        if c.get("text"):
            e2, n2 = M.score_text(c["text"], o["text"], lang)
            d["txt_e"] += e2; d["txt_n"] += n2
        d["loops"] += int(M.has_loop(M.normalise(o["text"], lang)) and not M.has_loop(M.normalise(r["text"], lang)))
        d["words"] += len(o["text"].split()); d["ref_words"] += len(r["text"].split())
        d["ts_bad"] += ts_problems(o["segments"], o["audio_s"]) if c.get("timestamps") else 0
    out = {}
    for k, d in by_kind.items():
        out[k] = {"n": d["n"], "wer_vs_ref": d["ref_e"] / max(d["ref_n"], 1), "err_vs_text": d["txt_e"] / d["txt_n"] if d["txt_n"] else None,
                  "identical": d["ident"], "new_loops": d["loops"], "ts_problems": d["ts_bad"], "words": d["words"], "ref_words": d["ref_words"]}
    return out


def lang_accuracy(clips, ours):
    ok = n = 0
    for c in clips:
        if c["kind"] != "clean" or c["lang"] != "en" and c["score_lang"] != "hi" or c["id"] not in ours:
            continue
        want = "en" if c["lang"] == "en" else "hi"
        n += 1
        ok += int(ours[c["id"]]["language"] == want)
    return ok / n if n else None


def run(quick, baseline, driver, qualify=False, refresh=False):
    clips = build_clips(refresh)
    ref = reference(clips, refresh)
    if quick:
        keep = [c for c in clips if c["kind"] in ("clean", "phone") and zlib.crc32(c["id"].encode()) % 3 == 0 or c["id"] in ("stress_silence", "stress_music", "cat_30s")]
        keep += [c for c in clips if c["kind"] == "real"][:4]
        clips = keep
    settings = SETTINGS if qualify else SETTINGS[:1]
    out = {"settings": [], "clips": len(clips)}
    for st in settings:
        env = dict(st["env"])
        if driver == "own":
            env["OJAS_CUDA_DRIVER"] = "own"
        items = [{"id": c["id"], "file": c["file"], "lang": c["lang"], "timestamps": c.get("timestamps", False) or c["kind"] == "stress"} for c in clips]
        ours = lib.transcribe(items, CLIPS / ("run-" + st["name"]), env=env)
        sc = score(clips, ref, ours)
        halluc = sum(1 for c in clips if c["kind"] == "stress" and len(ours.get(c["id"], {}).get("text", "").split()) >= 3)
        ref_halluc = sum(1 for c in clips if c["kind"] == "stress" and len(ref.get(c["id"], {}).get("text", "").split()) >= 3)
        la = lang_accuracy(clips, ours)
        speed = float(np.sum([o["ms"] for o in ours.values()]) / 1000)
        fails = []
        b = ((baseline or {}).get("settings") or [{}])[0].get("scores", {})
        for k, v in sc.items():
            if k == "stress":
                continue
            lim = (b.get(k, {}).get("wer_vs_ref", 0.0) if b else 0.0) + 0.01
            if v["wer_vs_ref"] > lim:
                fails.append(f"{k}: WER against PyTorch {100 * v['wer_vs_ref']:.2f}% over limit {100 * lim:.2f}%")
            if v["new_loops"]:
                fails.append(f"{k}: {v['new_loops']} looping transcripts the reference does not have")
            if v["ts_problems"]:
                fails.append(f"{k}: {v['ts_problems']} bad timestamps")
        if halluc > ref_halluc:
            fails.append(f"hallucination on silence/noise/music: {halluc} clips with 3+ words (reference {ref_halluc})")
        if la is not None and b and la < (b.get("lang_acc") or 0) - 0.05:
            fails.append(f"language detection {la:.2f} below baseline")
        out["settings"].append({"name": st["name"], "scores": {**sc, "lang_acc": la}, "stress_words": halluc, "ref_stress_words": ref_halluc, "decode_s": speed, "fails": fails})
    return out


def table(res):
    lines = ["whisper  setting      kind         n   WER vs PyTorch%  err vs text%  identical  loops  ts_bad  | stress hallucinations  lang_acc  status"]
    for s in res["settings"]:
        for k, v in s["scores"].items():
            if k == "lang_acc":
                continue
            et = "n/a" if v["err_vs_text"] is None else f"{100 * v['err_vs_text']:.1f}"
            lines.append(f"whisper  {s['name']:<12} {k:<12} {v['n']:<3} {100 * v['wer_vs_ref']:<16.2f} {et:<13} {v['identical']}/{v['n']:<7} {v['new_loops']:<6} {v['ts_problems']:<7}")
        lines.append(f"         {s['name']:<12} stress words {s['stress_words']} (reference {s['ref_stress_words']}), language accuracy {s['scores']['lang_acc']}, {s['decode_s']:.1f} s of decode  {'PASS' if not s['fails'] else 'FAIL'}")
        lines += [f"  FAIL whisper {s['name']}: {f}" for f in s["fails"]]
    return "\n".join(lines)


TARA_DIR = lib.STT_DIR / "hindi" / "tara"
TARA_SET = lib.CACHE / "stt-tara"


def run_tara(quick, baseline, driver):
    """The Hindi speech recogniser (a turbo-shaped Hindi fine-tune, run from its checkpoint folder) against PyTorch (fp16,
    greedy) on the Hindi and Hinglish clips of tools/whisper_direct, clean and as a telephone call, in the default mode and in
    the code-mixed mode. The limit of a set is the character error of PyTorch plus one point (or the baseline's plus one point)."""
    import os
    import subprocess
    import sys
    wd = lib.ROOT / "tools" / "whisper_direct"
    TARA_SET.mkdir(parents=True, exist_ok=True)
    if not (TARA_SET / "jobs.jsonl").exists():
        subprocess.run([lib.PY, "-I", str(wd / "build_hindi_set.py"), str(TARA_SET)], check=True, stdout=subprocess.DEVNULL)
    jobs = [json.loads(l) for l in open(TARA_SET / "jobs.jsonl")]
    if quick:
        keep = [j for j in jobs if j["id"].endswith("_s1_clean") or (j["id"].endswith("_s1_phone") and zlib.crc32(j["id"].encode()) % 2 == 0)]
        sub = TARA_SET / "quick"
        sub.mkdir(exist_ok=True)
        lib.write_jobs(sub / "jobs.jsonl", keep)
        work = sub
    else:
        work = TARA_SET
    gate = os.environ.get("OJAS_WHISPER_GATE") or str(lib.target_dir() / "examples" / "whisper_gate")
    env = {"OJAS_WHISPER_GATE": gate, "HF_HUB_OFFLINE": "1"}
    if driver == "own":
        env["OJAS_CUDA_DRIVER"] = "own"
    b = {st["name"]: st["scores"] for st in (baseline or {}).get("settings", [])}
    out = {"settings": [], "clips": len(jobs) if not quick else len(keep)}
    for mode in (["default"] if quick else ["default", "mixedcode"]):
        name = "tara" if mode == "default" else "tara-mixed"
        cmd = [lib.PY, "-I", str(wd / "compare.py"), str(TARA_DIR), name, str(work)] + (["--mode", mode] if mode != "default" else [])
        # the PyTorch reference of a mode is made once and kept
        if (work / f"{name}.ref.jsonl").exists():
            cmd.append("--skip-ref")
        p = subprocess.run(cmd, env={**os.environ, **env}, capture_output=True, text=True)
        if p.returncode:
            sys.exit(f"tara comparison failed:\n{p.stderr[-2000:]}")
        sc = json.load(open(work / f"{name}.score.json"))["score"]
        fails = []
        for k, v in sc.items():
            if k.endswith("/all") or k.startswith("hinglish-roman"):
                continue
            lim = (b.get(name, {}).get(k) or {}).get("cer", v["ref_cer"] or 0.0) + 0.01
            if v["cer"] > lim:
                fails.append(f"{k}: character error {100 * v['cer']:.2f}% over limit {100 * lim:.2f}% (PyTorch {100 * (v['ref_cer'] or 0):.2f}%)")
        out["settings"].append({"name": name, "scores": sc, "fails": fails})
    return out


def table_tara(res):
    lines = ["whisper-tara  mode/set                 n    CER%   WER%  PyTorch CER%  same tokens  same words  RTF    status"]
    for s in res["settings"]:
        for k, v in sorted(s["scores"].items()):
            lines.append(f"whisper-tara  {s['name']:<11} {k:<20} {v['clips']:<4} {100 * v['cer']:<6.2f} {100 * v['wer']:<6.2f} {100 * (v['ref_cer'] or 0):<13.2f} {v['same_tokens']}/{v['compared']:<9} {v['same_words']}/{v['compared']:<8} {v['rtf']:.3f}")
        lines.append(f"              {s['name']:<11} {'PASS' if not s['fails'] else 'FAIL'}")
        lines += [f"  FAIL whisper-tara {s['name']}: {f}" for f in s["fails"]]
    return "\n".join(lines)
