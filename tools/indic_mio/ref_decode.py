"""Reference decode: codes + global embedding -> wav (24 kHz)."""
import sys, json, numpy as np, torch, soundfile as sf
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import ref_codec

@torch.inference_mode()
def decode(m, codes, emb):
    codes = torch.tensor(codes, dtype=torch.long)
    return m.decode(global_embedding=emb.float(), content_token_indices=codes).float().numpy()

if __name__ == "__main__":
    src, embf, dst = sys.argv[1:4]
    m, _ = ref_codec.load()
    emb = torch.load(embf, map_location="cpu")
    codes = json.load(open(src))["codes"]
    w = decode(m, codes, emb)
    sf.write(dst, w, 24000); print(len(w) / 24000, "s", float(np.abs(w).max()))
