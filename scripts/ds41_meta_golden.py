"""Write golden/ds41/meta.json: the deepseek41.* metadata of shard 1 of a deepseek41 GGUF.

Usage: python3 -I scripts/ds41_meta_golden.py <shard-00001.gguf> <out.json>

Tokenizer keys and the 129280-entry Engram token map are left out (the file would be
megabytes); the token map is recorded as its length and maximum only, which is all the
config check uses. Tags: u = unsigned/signed scalar, x = float scalar, b = bool,
s = string, i = integer array, f = float array.
"""
import json
import struct
import sys

FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def main(path, out):
    f = open(path, "rb")

    def u(fmt):
        return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]

    def s():
        return f.read(u("Q")).decode("utf8", "replace")

    assert f.read(4) == b"GGUF"
    u("I")
    u("Q")
    nkv = u("Q")
    res = {}
    for _ in range(nkv):
        k = s()
        t = u("I")
        if t == 9:
            et = u("I")
            n = u("Q")
            if et == 8:
                for _ in range(n):
                    s()
                continue
            vals = struct.unpack("<%d%s" % (n, FMT[et]), f.read(struct.calcsize(FMT[et]) * n))
            if not k.startswith("deepseek41."):
                continue
            if k == "deepseek41.engram.token_map":
                res[k] = {"len": n, "max": max(vals)}
            elif et in (6, 12):
                res[k] = {"f": [float(x) for x in vals]}
            else:
                res[k] = {"i": [int(x) for x in vals]}
        else:
            v = s() if t == 8 else u(FMT[t])
            if not k.startswith("deepseek41."):
                continue
            if t == 8:
                res[k] = {"s": v}
            elif t == 7:
                res[k] = {"b": bool(v)}
            elif t in (6, 12):
                res[k] = {"x": float(v)}
            else:
                res[k] = {"u": int(v)}
    json.dump(res, open(out, "w"), indent=0, sort_keys=True)


main(sys.argv[1], sys.argv[2])
