"""Reference token generation for corpus rows: ref_gen_many.py CORPUS.jsonl OUTDIR seed [ids...]  (one json of codes per id)."""
import sys, json, os, torch
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import ref_gen
rows = [json.loads(l) for l in open(sys.argv[1])]
out, seed = sys.argv[2], int(sys.argv[3]); want = set(sys.argv[4:])
os.makedirs(out, exist_ok=True)
tok, model = ref_gen.load()
for r in rows:
    if want and r["id"] not in want: continue
    p, g = ref_gen.gen(tok, model, r["text"], seed=seed, max_new=1024)
    codes = [t - ref_gen.OFF for t in g if ref_gen.OFF <= t < ref_gen.OFF + 12800]
    json.dump({"id": r["id"], "text": r["text"], "prompt": p, "gen": g, "codes": codes, "seed": seed}, open(f"{out}/{r['id']}.json", "w"), ensure_ascii=False)
    print(r["id"], len(codes), "hit_max" if len(g) >= 1024 else "", flush=True)
