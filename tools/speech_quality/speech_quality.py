#!/usr/bin/env python3
"""The speech quality gate: `tools/speech_quality.sh [--quick] [--model kokoro|veena|svara|rumik|whisper|all] [--driver vendor|own]`.

Speaks the corpus (tools/speech_corpus/corpus.jsonl) with the engine, transcribes the audio with the engine's own
Whisper large-v3-turbo, and compares audio and transcripts with the models' own PyTorch pipelines (the reference,
built once into the cache) and with the checked-in baseline (docs/speech_quality_baseline.json). Whisper is checked
against PyTorch Whisper on synthesised and phone-quality clips. The exit status is 1 when a metric is worse than its
limit; the limits are three standard deviations of what sampling alone moves the metric by (see docs/SPEECH_QUALITY.md).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402
import tts_eval as T  # noqa: E402

BASELINE = lib.ROOT / "docs" / "speech_quality_baseline.json"
# the shipped setting of each model: what the gate checks by default
SHIPPED = {"kokoro": {"name": "default", "env": {}},
           "veena": {"name": "int4-calibrated", "quant": "int4", "weights": str(lib.CAL_DIR / "veena.int4cal.ojpk")},
           "svara": {"name": "int4-calibrated", "quant": "int4", "weights": str(lib.CAL_DIR / "svara-tts-v1.int4cal.ojpk")},
           "rumik": {"name": "int8", "quant": "int8"}, "indic-mio": {"name": "bf16", "quant": "bf16"}}
# every setting that exists, for --qualify
QUALIFY = {
    "kokoro": [{"name": "default"}, {"name": "sums-f32", "env": {"OJAS_TTS_SUMS": "f32"}}, {"name": "sums-f16", "env": {"OJAS_TTS_SUMS": "f16"}},
               {"name": "hsum-off", "env": {"OJAS_TTS_HSUM": "off"}}],
    "veena": [{"name": q, "quant": q} for q in ("bf16", "int8", "int4", "int4e")] + [SHIPPED["veena"]],
    "svara": [{"name": q, "quant": q} for q in ("bf16", "int8", "int4", "int4e")] + [SHIPPED["svara"]],
    "rumik": [{"name": q, "quant": q} for q in ("bf16", "int8", "int4", "int4e")],
    "indic-mio": [{"name": q, "quant": q} for q in ("bf16", "int8", "int4", "int4e")]
    + [{"name": "bf16-k50", "quant": "bf16", "extra": ["--tts-top-k", "50"]}, {"name": "bf16-live", "quant": "bf16", "extra": ["--tts-stream"]},
       {"name": "int4e-k50", "quant": "int4e", "extra": ["--tts-top-k", "50"]}],
}
QUICK_CAP = 21
REF_VIA_OJAS = {"svara", "rumik"}


def subset(model, rows, quick):
    """All sentences of the model; in quick mode twenty-one of them, taken round-robin over the languages so each language the model
    speaks is covered, one sentence of a new category at a time."""
    rows = [r for r in rows if model in r["models"]]
    if not quick:
        return rows
    by_lang = {}
    for r in rows:
        by_lang.setdefault(r["lang"], []).append(r)
    seen, out = set(), []
    for _ in range(max(len(v) for v in by_lang.values())):
        for lang, rs in by_lang.items():
            for r in rs:
                if (lang, r["cat"]) not in seen and len(out) < QUICK_CAP:
                    seen.add((lang, r["cat"]))
                    out.append(r)
                    break
    return out


def ref_dir(model):
    return lib.CACHE / "ref" / model


def ensure_reference(model, allow_build=True):
    """The reference clips, their transcripts and records, built once."""
    d = ref_dir(model)
    rec = d / "records.json"
    if rec.exists():
        return json.load(open(rec))
    if not allow_build:
        sys.exit(f"no reference for {model} under {d}; run once with --refresh-ref (it takes 10 to 25 minutes)")
    rows = subset(model, lib.corpus(), False)
    seeds = [0, 1] if model == "kokoro" else lib.REF_SEEDS
    lib.log(f"[{model}] building the reference with the PyTorch pipeline: {len(rows)} sentences x {len(seeds)}")
    jobs = lib.make_jobs(model, rows, seeds)
    wav = d / "wav"
    if model in REF_VIA_OJAS:
        # the PyTorch run of this model is too slow for four seeds on a shared card: its reference is the engine's own bfloat16
        # weights, which the golden tests tie to PyTorch (logits within 4e-3); PyTorch itself is run on a subset (see docs)
        stats = lib.gen_ojas(model, jobs, wav, quant="bf16", resume=True)
    else:
        stats = lib.gen_reference(model, jobs, wav)
    asr = asr_for(rows, wav, [j["id"] for j in jobs], d / "asr")
    recs = T.records_for(model, rows, wav, asr, stats, seeds)
    T.add_mel(recs, recs, wav, wav, model, seeds)
    json.dump(recs, open(rec, "w"))
    return recs


def asr_for(rows, wav_dir, keys, workdir, env=None):
    by_id = {r["id"]: r for r in rows}
    langs = {k: lib.asr_lang(by_id[k.rsplit("_s", 1)[0]]) for k in keys}
    return lib.asr_wavs(wav_dir, langs, workdir, env=env)


def run_config(model, cfg, quick, driver, tag=None):
    """Speak the corpus with one setting of the engine; returns the clip records and the wall time of each stage."""
    rows = subset(model, lib.corpus(), quick)
    seeds = [0] if model == "kokoro" else [1] if quick else lib.TEST_SEEDS
    jobs = lib.make_jobs(model, rows, seeds)
    tag = os.environ.get("OJAS_RUN_TAG", "")
    out = lib.CACHE / "runs" / f"{model}-{cfg['name']}-{'quick' if quick else 'full'}{'-' + tag if tag else ''}"
    t0 = time.time()
    # clips are spoken in slices of thirty with the card lock released between them; OJAS_GATE_RESUME=1 keeps the clips of a
    # stopped run of the same setting, otherwise the run starts again
    if not os.environ.get("OJAS_GATE_RESUME"):
        (out / "wav" / "stats.jsonl").unlink(missing_ok=True)
    stats = lib.gen_ojas(model, jobs, out / "wav", quant=cfg.get("quant"), weights=cfg.get("weights"), env=cfg.get("env"), extra=cfg.get("extra"), driver=driver, resume=True)
    t1 = time.time()
    asr = asr_for(rows, out / "wav", [j["id"] for j in jobs], out / "asr", env=None)
    t2 = time.time()
    recs = T.records_for(model, rows, out / "wav", asr, stats, seeds)
    ref = ensure_reference(model, allow_build=False)
    T.add_mel(recs, ref, out / "wav", ref_dir(model) / "wav", model, lib.REF_SEEDS if model != "kokoro" else [0, 1])
    t3 = time.time()
    return recs, {"generate_s": t1 - t0, "asr_s": t2 - t1, "metrics_s": t3 - t2}


def noise_for(model, ref, quick):
    rows = subset(model, lib.corpus(), quick)
    ids = {r["id"] for r in rows}
    refdur = T.ref_durations(ref)
    if model == "kokoro":
        return kokoro_noise(ref, refdur, ids)
    n_test, n_ref = (1, 3) if quick else (2, 2)
    return T.noise(ref, refdur, ids, n_test, n_ref, lib.REF_SEEDS)


def kokoro_noise(ref, refdur, ids):
    """Two reference runs of the deterministic model differ only in the vocoder's noise: the spread of the
    per-sentence differences, as the standard error of a group mean."""
    import numpy as np
    out = {}
    a = {k: r for k, r in ref.items() if k.endswith("_s0") and r["id"] in ids}
    b = {k.replace("_s0", "_s1"): r for k, r in a.items() if k.replace("_s0", "_s1") in ref}
    ga, gb = T.aggregate(a, refdur), T.aggregate({k: ref[k] for k in b}, refdur)
    import math
    d = {}
    for name, kind, _ in T.SPEC:
        if name in ("clip", "dc", "gap", "repeat", "tail", "lead", "mel"):
            continue
        per = []
        for i in {r["id"] for r in a.values()}:
            ra, rb = ref[f"{i}_s0"], ref[f"{i}_s1"]
            if name == "err":
                if "err_n" in ra and "err_n" in rb:
                    per.append(ra["err_e"] / ra["err_n"] - rb["err_e"] / rb["err_n"])
            elif name == "bad":
                continue
            elif name == "dur":
                per.append(math.log(ra["dur"]) - math.log(rb["dur"]))
            elif name == "band":
                per.append(max(abs(x - y) for x, y in zip(ra["bands_db"], rb["bands_db"])))
            else:
                key = {"rms": "rms_db", "f0sd": "f0_sd_st", "voiced": "f0_voiced", "clicks": "clicks_per_s"}[name]
                per.append(ra[key] - rb[key])
        if per:
            # an error rate or a mean over N sentences moves by sd / sqrt(N); two runs differ by sqrt(2) of that
            d[name] = float(np.std(per) / math.sqrt(len(per)) * 2 ** 0.5) if name != "band" else float(np.mean(per) / 2)
    out["en"] = d
    return out


def fmt(v, p=3):
    return "n/a" if v != v else f"{v:.{p}f}"


def table(rows_out):
    hdr = ["model", "setting", "group", "n", "err%", "ref err%", "bad", "dur", "mel", "ref mel", "rms dB", "f0sd", "clicks/s", "status"]
    lines = [hdr]
    for r in rows_out:
        t, ref = r["test"], r["ref"]
        lines.append([r["model"], r["setting"], r["group"], str(t["n"]), fmt(100 * t["err"], 1), fmt(100 * ref["err"], 1), fmt(t["bad"], 2), fmt(t["dur"], 3),
                      fmt(t["mel"], 3), fmt(ref["mel"], 3), fmt(t["rms"], 1), fmt(t["f0sd"], 2), fmt(t["clicks"], 2), "PASS" if not r["fails"] else "FAIL"])
    w = [max(len(l[i]) for l in lines) for i in range(len(hdr))]
    return "\n".join("  ".join(c.ljust(w[i]) for i, c in enumerate(l)) for l in lines)


def evaluate_tts(model, cfg, quick, driver, baseline, qualify=False):
    ref = ensure_reference(model, allow_build=False)
    recs, timing = run_config(model, cfg, quick, driver)
    refdur = T.ref_durations(ref)
    ids = {r["id"] for r in subset(model, lib.corpus(), quick)}
    ref_sub = {k: r for k, r in ref.items() if r["id"] in ids}
    tg = T.aggregate(recs, refdur)
    rg = T.aggregate(ref_sub, refdur, leave_one_out=model != "kokoro")
    sig = noise_for(model, ref, quick)
    base = (baseline or {}).get(model, {}).get("quick" if quick else "full", {}).get("groups", {})
    out = []
    for g, t in sorted(tg.items()):
        if g not in rg:
            continue
        b = base.get(g, {}).get("test") if not qualify else None
        fails = T.compare(t, rg[g], sig, b, g)
        out.append({"model": model, "setting": cfg["name"], "group": g, "test": t, "ref": rg[g], "fails": fails, "sigma": sig.get(g, {})})
    return out, timing, tg, rg, sig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="a subset of sentences, one seed (about 2 minutes)")
    ap.add_argument("--model", default="all", help="kokoro, veena, svara, whisper or all")
    ap.add_argument("--driver", default="vendor", choices=["vendor", "own"], help="CUDA driver the engine runs on (OJAS_CUDA_DRIVER)")
    ap.add_argument("--json", default=None, help="result file (default: <cache>/last_result.json)")
    ap.add_argument("--qualify", action="store_true", help="every weight format and kernel setting, ungated (writes the qualification table)")
    ap.add_argument("--setting", action="append", help="MODEL:NAME of a setting to run instead of the shipped one (repeatable); NAME is a format (bf16 int8 int4 int4e) or a Kokoro setting")
    ap.add_argument("--weights", help="calibrated four-bit weights file for the setting under test (tts-llm models)")
    ap.add_argument("--refresh-ref", action="store_true", help="build the PyTorch reference clips when missing (10 to 25 minutes a model)")
    ap.add_argument("--write-baseline", action="store_true", help="write the results as docs/speech_quality_baseline.json")
    a = ap.parse_args()
    models = ["kokoro", "veena", "svara", "whisper"] if a.model == "all" else a.model.split(",")
    models = [x for m in models for x in (["whisper", "whisper-tara"] if m == "whisper" else [m])]
    baseline = json.load(open(BASELINE)) if BASELINE.exists() else {}
    mode = "quick" if a.quick else "full"
    xid0 = lib.xid_count()
    result = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "mode": "quick" if a.quick else "full", "driver": a.driver, "card_at_start": lib.card_note(), "models": {}}
    lines, failed = [], False
    t_start = time.time()
    for m in models:
        if m == "whisper-tara":
            import stt_eval
            res = stt_eval.run_tara(a.quick, (baseline.get("whisper-tara") or {}).get(mode), a.driver)
            result["models"]["whisper-tara"] = res
            lines.append(stt_eval.table_tara(res))
            failed |= any(r["fails"] for r in res["settings"])
            continue
        if m == "whisper":
            import stt_eval
            res = stt_eval.run(a.quick, (baseline.get("whisper") or {}).get(mode), a.driver, qualify=a.qualify, refresh=a.refresh_ref)
            result["models"]["whisper"] = res
            lines.append(stt_eval.table(res))
            failed |= any(r["fails"] for r in res["settings"])
            continue
        if a.refresh_ref:
            ensure_reference(m)
        settings = [SHIPPED[m]] if not a.qualify else QUALIFY[m]
        if a.setting:
            want = [s.split(":", 1)[1] for s in a.setting if s.split(":", 1)[0] == m]
            if want:
                settings = [next((c for c in QUALIFY[m] if c["name"] == w), {"name": w, "quant": w}) for w in want]
        if a.weights:
            settings = [{**s, "weights": a.weights, "name": s["name"] + "-calibrated"} for s in settings]
        allrows = []
        for cfg in settings:
            out, timing, tg, rg, sig = evaluate_tts(m, cfg, a.quick, a.driver, baseline, qualify=a.qualify)
            allrows += out
            result["models"].setdefault(m, {})[cfg["name"]] = {"timing": timing, "groups": {r["group"]: {"test": r["test"], "ref": r["ref"], "fails": r["fails"], "sigma": r["sigma"]} for r in out}}
            failed |= any(r["fails"] for r in out) and not a.qualify
        lines.append(table(allrows))
        for r in allrows:
            for f in r["fails"]:
                lines.append(f"  FAIL {r['model']} {r['setting']} [{r['group']}]: {f}")
    xid1 = lib.xid_count()
    result["xid_before"], result["xid_after"], result["wall_s"] = xid0, xid1, time.time() - t_start
    print("\n\n".join(lines))
    print(f"\nwall {result['wall_s']:.0f} s, card at start: {result['card_at_start']}, Xid count {xid0} -> {xid1}")
    if xid1 > xid0:
        print("XID COUNT ROSE: stop all card work")
        failed = True
    out = Path(a.json) if a.json else lib.CACHE / "last_result.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(out, "w"), indent=1, default=lambda o: None if o != o else str(o))
    if a.write_baseline:
        write_baseline(result, a)
    print("PASS" if not failed else "FAIL", "->", out)
    sys.exit(1 if failed else 0)


def write_baseline(result, a):
    base = json.load(open(BASELINE)) if BASELINE.exists() else {}
    for m, v in result["models"].items():
        if m in ("whisper", "whisper-tara"):
            base.setdefault(m, {})["quick" if a.quick else "full"] = v
            continue
        name = SHIPPED[m]["name"] if not a.setting else list(v)[0]
        base.setdefault(m, {})["quick" if a.quick else "full"] = {"setting": name, "groups": {g: {"test": d["test"], "ref": d["ref"], "sigma": d["sigma"]} for g, d in v[name]["groups"].items()}}
    json.dump(base, open(BASELINE, "w"), indent=1, default=lambda o: None if o != o else str(o))


if __name__ == "__main__":
    main()
