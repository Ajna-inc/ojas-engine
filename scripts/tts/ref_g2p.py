import sys, json
from misaki import en
import spacy
g2p = en.G2P(trf=False, british=False, fallback=None)
out = []
for line in open(sys.argv[1], encoding="utf-8"):
    line = line.strip()
    if line:
        ps, _ = g2p(line)
        out.append({"text": line, "ps": ps})
json.dump(out, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
