"""Write lexicon.tsv for the host phonemiser from the pronunciation lists the model's authors publish
(the `misaki` package: us_gold.json, us_silver.json).  usage: make_lexicon.py <out.tsv>
Entries with several readings keep the DEFAULT one."""
import json, sys, importlib.resources as r
from misaki import data
rows = []
for kind, name in (("G", "us_gold.json"), ("S", "us_silver.json")):
    with r.open_text(data, name) as f:
        for w, v in json.load(f).items():
            if isinstance(v, dict):
                v = v.get("DEFAULT")
            if v and "\t" not in w and "\n" not in w:
                rows.append(f"{w}\t{v}\t{kind}")
open(sys.argv[1], "w", encoding="utf-8").write("\n".join(rows) + "\n")
print(len(rows), "entries")
