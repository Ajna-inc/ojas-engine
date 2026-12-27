"""Per-clip records, group aggregates, noise and comparison for the text-to-speech part of the gate."""
import json
import math
import random
from pathlib import Path

import numpy as np

import lib
import metrics as M

BANDS = 4
# (name, kind, floor): kind "hi" = higher is worse, "two" = either way is worse, "max" = a worst case that must not exceed the reference's
SPEC = [
    ("err", "hi", 0.02), ("bad", "hi", 0.05), ("dur", "two", 0.04), ("mel", "hi", 0.06), ("rms", "two", 1.0),
    ("f0sd", "two", 0.4), ("voiced", "two", 0.05), ("band", "two", 1.0), ("clicks", "hi", 0.1),
    ("clip", "max", 1e-4), ("dc", "max", 0.002), ("gap", "max", 0.3), ("repeat", "max", 0.02), ("tail", "max", 0.4), ("lead", "max", 0.4),
]
SPEC_D = {n: (k, f) for n, k, f in SPEC}


def clip_record(row, wav, stats, asr_text):
    a, sr = lib.read_wav(wav)
    assert sr == 24000, sr
    rec = {"id": row["id"], "lang": row["lang"], "cat": row["cat"], "stats": stats or {}}
    rec.update(M.clip_metrics(a))
    if row.get("ref", True):
        e, n = M.score_text(row["text"], asr_text, lib.score_lang(row))
        rec.update({"err_e": e, "err_n": n})
    rec["asr"] = asr_text
    return rec


def records_for(model, rows, wav_dir, asr, stats, seeds, suffix=""):
    """records[f'{id}_s{seed}'] for every clip under `wav_dir`."""
    out = {}
    for r in rows:
        for s in seeds:
            key = f"{r['id']}_s{s}"
            wav = Path(wav_dir) / f"{key}.wav"
            if not wav.exists():
                continue
            rec = clip_record(r, wav, stats.get(key), asr.get(key, {}).get("text", ""))
            rec["seed"] = s
            rec["asr_lang"] = asr.get(key, {}).get("language")
            out[key] = rec
    return out


def add_mel(recs, ref_recs, wav_dir, ref_wav_dir, model, ref_seeds):
    """Spectral distance of every clip to reference clips of the same text: the next three reference seeds
    (for a reference clip, the three other ones); Kokoro compares the one reference run with the other."""
    cache = {}

    def load(d, key):
        k = (str(d), key)
        if k not in cache:
            cache[k] = lib.read_wav(Path(d) / f"{key}.wav")[0]
        return cache[k]

    for key, r in recs.items():
        same = Path(wav_dir) == Path(ref_wav_dir)
        if model == "kokoro":
            others = [f"{r['id']}_s1" if r["seed"] == 0 and same else f"{r['id']}_s0"] if same else [f"{r['id']}_s0", f"{r['id']}_s1"]
        else:
            idx = ref_seeds.index(r["seed"]) if same else None
            if same:
                others = [f"{r['id']}_s{ref_seeds[(idx + k) % len(ref_seeds)]}" for k in (1, 2, 3)]
            else:
                pos = (r["seed"] - 1) % len(ref_seeds)
                others = [f"{r['id']}_s{ref_seeds[(pos + k) % len(ref_seeds)]}" for k in (0, 1, 2)]
        a = load(wav_dir, key)
        ds = []
        for o in others:
            if not (Path(ref_wav_dir) / f"{o}.wav").exists() or len(a) < 2400:
                continue
            b = load(ref_wav_dir, o)
            if len(b) >= 2400:
                ds.append(M.aligned_mel_distance(a, b))
        r["mel"] = float(np.nanmean(ds)) if ds else float("nan")


def _bad(r, ref_dur):
    flags = []
    if r.get("empty"):
        return ["empty"]
    ratio = r["dur"] / ref_dur if ref_dur else 1.0
    if ratio > 1.6:
        flags.append("long")
    if ratio < 0.6:
        flags.append("short")
    if r.get("err_n") and r["err_e"] / r["err_n"] > 0.5:
        flags.append("garbled")
    if r["stats"].get("hit_max") and r["stats"].get("tokens", 0) > 100:
        flags.append("hit_max")
    return flags


def ref_durations(ref_recs):
    d = {}
    for r in ref_recs.values():
        d.setdefault(r["id"], []).append(r["dur"])
    return d


def aggregate(recs, ref_dur, group_of=lambda r: r["lang"], leave_one_out=False):
    """Group metrics. `ref_dur[id]` lists the reference durations of each sentence; for reference clips the clip's
    own duration is left out of the mean."""
    groups = {}
    for key, r in recs.items():
        groups.setdefault(group_of(r), []).append(r)
    out = {}
    for g, rs in groups.items():
        e = sum(r.get("err_e", 0) for r in rs if "err_n" in r)
        n = sum(r.get("err_n", 0) for r in rs if "err_n" in r)
        bad = 0
        sd_test = {}
        for r in rs:
            durs = list(ref_dur[r["id"]])
            if leave_one_out:
                durs.remove(r["dur"]) if r["dur"] in durs else None
            rd = float(np.mean(durs)) if durs else r["dur"]
            if _bad(r, rd):
                bad += 1
            sd_test.setdefault(r["id"], []).append(r["dur"])
        td = sum(np.mean(v) for v in sd_test.values())
        rdsum = sum(np.mean(ref_dur[i]) for i in sd_test)
        ok = [r for r in rs if not r.get("empty")]
        m = lambda k: float(np.mean([r[k] for r in ok])) if ok else float("nan")
        bands = np.mean([r["bands_db"] for r in ok], axis=0) if ok else np.full(4, np.nan)
        mel = [r["mel"] for r in ok if r.get("mel") == r.get("mel")]
        out[g] = {
            "n": len(rs), "sentences": len(sd_test), "err": e / n if n else float("nan"), "bad": bad / len(rs), "dur": td / rdsum,
            "mel": float(np.mean(mel)) if mel else float("nan"), "rms": m("rms_db"), "f0sd": m("f0_sd_st"), "voiced": m("f0_voiced"),
            "band": [float(b) for b in bands], "clicks": m("clicks_per_s"),
            "clip": max((r["clip_frac"] for r in ok), default=0.0), "dc": max((r["dc"] for r in ok), default=0.0),
            "gap": max((r["gap_s"] for r in ok), default=0.0), "repeat": max((r["repeat_sim"] for r in ok), default=0.0),
            "tail": max((r["tail_s"] for r in ok), default=0.0), "lead": max((r["lead_s"] for r in ok), default=0.0),
            "flags": {r["id"] + f"_s{r['seed']}": _bad(r, float(np.mean(ref_dur[r["id"]]))) for r in rs if _bad(r, float(np.mean(ref_dur[r["id"]])))},
        }
    return out


def noise(ref_recs, ref_dur, rows_ids, n_test, n_ref, ref_seeds, draws=40, seed=7):
    """Standard deviation of every metric's difference between two disjoint random draws of seeds from the
    reference clips (`n_test` against `n_ref` per sentence): what sampling alone moves a group metric by."""
    rng = random.Random(seed)
    by_id = {}
    for k, r in ref_recs.items():
        if r["id"] in rows_ids:
            by_id.setdefault(r["id"], {})[r["seed"]] = (k, r)
    diffs = {}
    for _ in range(draws):
        a, b = {}, {}
        for i, d in by_id.items():
            seeds = list(d)
            rng.shuffle(seeds)
            for s in seeds[:n_test]:
                a[d[s][0]] = d[s][1]
            for s in seeds[n_test:n_test + n_ref]:
                b[d[s][0]] = d[s][1]
        ga, gb = aggregate(a, ref_dur), aggregate(b, ref_dur)
        for g in ga:
            if g not in gb:
                continue
            for name, kind, _ in SPEC:
                if name in ("clip", "dc", "gap", "repeat", "tail", "lead"):
                    continue
                if name == "dur":
                    v = math.log(ga[g]["dur"]) - math.log(gb[g]["dur"])
                elif name == "band":
                    v = max(abs(x - y) for x, y in zip(ga[g]["band"], gb[g]["band"]))
                else:
                    v = ga[g][name] - gb[g][name]
                if v == v:
                    diffs.setdefault(g, {}).setdefault(name, []).append(v)
    return {g: {n: float(np.std(v)) for n, v in d.items()} for g, d in diffs.items()}


def margins(sig, g, name, sigma_mult=3.0):
    kind, floor = SPEC_D[name]
    s = sig.get(g, {}).get(name, 0.0)
    return max(sigma_mult * s, floor)


def compare(t, r, sig, base=None, g=None):
    """Failures of one group's test metrics `t` against the reference `r` (and the checked-in baseline `base`)."""
    fails = []
    for name, kind, floor in SPEC:
        if t[name] != t[name] and name != "mel":
            continue
        if name == "mel" and (t["mel"] != t["mel"] or r["mel"] != r["mel"]):
            continue
        m = margins(sig, g, name)
        if name == "dur":
            d, label = abs(math.log(t["dur"]) - math.log(r["dur"])), "duration ratio"
        elif name == "band":
            d, label = max(abs(a - b) for a, b in zip(t["band"], r["band"])), "band energy dB"
        elif kind == "two":
            d, label = abs(t[name] - r[name]), name
        else:
            d, label = t[name] - r[name], name
        if name in ("clip", "dc", "gap", "repeat", "tail", "lead"):
            m = floor
        if name == "dur":
            m = max(3 * sig.get(g, {}).get("dur", 0.0), math.log(1 + floor))
        if d > m:
            fails.append(f"{label}: {d:+.3f} over reference (limit {m:.3f})")
        if base is not None and name not in ("clip", "dc", "gap", "repeat", "tail", "lead"):
            if name == "dur":
                bd = abs(math.log(t["dur"]) - math.log(base["dur"]))
            elif name == "band":
                bd = max(abs(a - b) for a, b in zip(t["band"], base["band"]))
            elif kind == "two":
                bd = abs(t[name] - base[name])
            else:
                bd = t[name] - base[name]
            if bd > 1.5 * m:
                fails.append(f"{label}: {bd:+.3f} over the checked-in baseline (limit {1.5 * m:.3f})")
    return fails
