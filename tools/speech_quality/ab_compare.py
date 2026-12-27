"""Compare two gate results (two builds, or two settings) group by group against the noise limits.

    ab_compare.py <a.json> <b.json>     prints, for each model setting and group, B minus A on every metric and PASS or FAIL
"""
import json
import math
import sys

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import tts_eval as T

a, b = (json.load(open(p)) for p in sys.argv[1:3])
bad = False
for model, sets in a["models"].items():
    if model == "whisper":
        continue
    for name, sa in sets.items():
        sb = b["models"][model][name]
        for g, ga in sa["groups"].items():
            gb = sb["groups"][g]
            ta, tb, sig = ga["test"], gb["test"], ga["sigma"]
            fails, cells = [], []
            for metric, kind, floor in T.SPEC:
                if metric in ("clip", "dc", "gap", "repeat", "tail", "lead"):
                    d, m = tb[metric] - ta[metric], floor
                elif metric == "dur":
                    d, m = math.log(tb["dur"]) - math.log(ta["dur"]), max(3 * sig.get("dur", 0), math.log(1 + floor))
                elif metric == "band":
                    d, m = max(abs(x - y) for x, y in zip(tb["band"], ta["band"])), T.margins({g: sig}, g, metric)
                else:
                    d, m = tb[metric] - ta[metric], T.margins({g: sig}, g, metric)
                if d != d:
                    continue
                worse = abs(d) > m if kind == "two" or metric == "dur" else d > m
                cells.append(f"{metric} {d:+.3f}/{m:.3f}")
                if worse:
                    fails.append(metric)
            bad |= bool(fails)
            print(f"{model} {name} [{g}] n={ta['n']}: {'FAIL ' + ','.join(fails) if fails else 'PASS'}\n    " + "  ".join(cells))
print("OVERALL", "FAIL" if bad else "PASS")
