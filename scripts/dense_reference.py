#!/usr/bin/env python3
"""Write the reference file read by crates/ojas-cuda/examples/dense_gate.rs.

Needs a reference engine's server running on the same GGUF (greedy, no chat template), with
/tokenize and /completion taking and returning token ids. With $HOME_DIR its release folder and
$SERVER the name of its server binary, e.g.
  cd $HOME_DIR && ./sys/ld-linux-x86-64.so.2 --library-path $PWD:$PWD/sys:/usr/lib/x86_64-linux-gnu \
      ./$SERVER -m model.gguf -ngl 0 -c 1024 --port 18099 --host 127.0.0.1
then
  scripts/dense_reference.py http://127.0.0.1:18099 "prompt text" 64 ref.txt

ref.txt has two lines of token ids: "prompt: ..." and "reference: ...".
"""
import json, sys, urllib.request

def post(url, body):
    r = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r))

base, prompt, n, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
ids = post(base + "/tokenize", {"content": prompt})["tokens"]
d = post(base + "/completion", {"prompt": ids, "n_predict": n, "temperature": 0, "top_k": 1,
                                 "return_tokens": True, "cache_prompt": False})
with open(out, "w") as f:
    f.write("prompt: " + " ".join(map(str, ids)) + "\n")
    f.write("reference: " + " ".join(map(str, d["tokens"])) + "\n")
print(len(ids), "prompt ids,", len(d["tokens"]), "reference ids")
