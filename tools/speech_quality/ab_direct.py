"""Two engine binaries, one model, one format, no PyTorch reference needed: speak the corpus subset with both and compare the
transcript error against the text and the artefact detectors, group by group.

    ab_direct.py <model> <format> <binary A> <binary B> [--quick] [--seeds 1,2,3]
"""
import os
import sys
from pathlib import Path

import numpy as np

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib
import speech_quality as sq
import tts_eval as T

model, quant, bins = sys.argv[1], sys.argv[2], sys.argv[3:5]
quick = "--quick" in sys.argv
seeds = [int(x) for x in sys.argv[sys.argv.index("--seeds") + 1].split(",")] if "--seeds" in sys.argv else [1, 2, 3]
rows = sq.subset(model, lib.corpus(), quick)
jobs = lib.make_jobs(model, rows, seeds)
res = {}
for tag, b in zip("AB", bins):
    os.environ["OJAS_BIN"] = b
    out = lib.CACHE / "runs" / f"ab-{model}-{quant}-{tag}"
    stats = lib.gen_ojas(model, jobs, out / "wav", quant=quant)
    asr = sq.asr_for(rows, out / "wav", [j["id"] for j in jobs], out / "asr")
    res[tag] = T.records_for(model, rows, out / "wav", asr, stats, seeds)
    secs = sum(s["total_s"] for s in stats.values())
    print(f"{tag}: {len(res[tag])} clips, {sum(s['tokens'] for s in stats.values()) / secs:.0f} tokens/s over the run (shared card)")
for g in sorted({r["lang"] for r in res["A"].values()}):
    line = f"[{g}]"
    for tag in "AB":
        rs = [r for r in res[tag].values() if r["lang"] == g and "err_n" in r]
        e = sum(r["err_e"] for r in rs) / max(sum(r["err_n"] for r in rs), 1)
        ok = [r for r in res[tag].values() if r["lang"] == g and not r.get("empty")]
        line += (f"  {tag}: err {100 * e:.1f}%  dur {np.mean([r['dur'] for r in ok]):.2f}s  rms {np.mean([r['rms_db'] for r in ok]):.1f}dB  clicks {max(r['clicks_per_s'] for r in ok):.2f}/s  "
                 f"gap {max(r['gap_s'] for r in ok):.2f}s  repeat {max(r['repeat_sim'] for r in ok):.2f}  clip {max(r['clip_frac'] for r in ok):.4f}  hit_max {sum(bool(r['stats'].get('hit_max')) for r in ok)}")
    print(line)
# per sentence agreement of duration between the builds
d = [r["dur"] / res["A"][k]["dur"] for k, r in res["B"].items() if k in res["A"] and res["A"][k]["dur"] > 0]
print(f"B/A duration ratio per clip: mean {np.mean(d):.3f}  min {min(d):.2f}  max {max(d):.2f}")
