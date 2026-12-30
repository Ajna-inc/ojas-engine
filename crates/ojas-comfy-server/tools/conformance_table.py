#!/usr/bin/env python3
"""Writes the conformance table (markdown) and a copy of the results json from a conformance run.
usage: conformance_table.py RESULTS.json OUT_DIR [PREVIOUS_TABLE_BASELINE_PASS]"""
import json, sys, collections, os, shutil
res = json.load(open(sys.argv[1])); out = sys.argv[2]
base = sys.argv[3] if len(sys.argv) > 3 else '9'
loc = [r for r in res if 'missing_in_ours' in r]
cloud = [r for r in loc if 'None' in r['missing_in_ours']]
rest = [r for r in loc if 'None' not in r['missing_in_ours']]
full = [r for r in rest if not r['missing_in_ours']]
ok = sum(r['result'] == 'pass' for r in res)
L = [f"{len(res)} templates; ours passes {ok} (runs to success on the stand-in engine); {len(cloud)} need cloud (API) nodes and stay out; {len(rest)} are local; {len(full)} of those have every node implemented, {sum(r['result']=='pass' for r in full)} of them pass", "",
     f"Baseline before the first lane: {base} pass.", "", "## Local templates with every node implemented but not passing, by cause", ""]
for k, v in collections.Counter(r['result'][:140] for r in full if r['result'] != 'pass').most_common(): L.append(f"- {v}: {k}")
L += ["", "## Missing nodes of the local templates (templates that name each)", "", "| node | templates |", "|---|---|"]
c = collections.Counter(m for r in rest for m in r['missing_in_ours'])
for k, v in c.most_common(60): L.append(f"| {k} | {v} |")
os.makedirs(out, exist_ok=True)
open(out + '/comfy-app2-conformance-table.md', 'w').write('\n'.join(L) + '\n')
json.dump(res, open(out + '/comfy-app2-conformance-results.json', 'w'))
print(L[0])
