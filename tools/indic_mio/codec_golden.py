"""Golden for the MioCodec decoder: codes + voice -> stage outputs and waveform from the reference (fp32, CPU).

    codec_golden.py CODES.json VOICE.pt OUT.safetensors [first_n_codes]
"""
import sys, json, numpy as np, torch
from safetensors.numpy import save_file
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import ref_codec

src, voice, out = sys.argv[1:4]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 10**9
codes = json.load(open(src))["codes"][:n]
emb = torch.load(voice, map_location="cpu").float()
m, _ = ref_codec.load()
st = {}
def hook(name):
    def f(mod, inp, outp): st[name] = (outp[0] if isinstance(outp, tuple) else outp).detach().float().squeeze(0).numpy()
    return f
m.wave_prenet.register_forward_hook(hook("prenet"))
m.wave_prior_net.register_forward_hook(hook("prior"))
m.wave_decoder.register_forward_hook(hook("decoder"))
m.wave_post_net.register_forward_hook(hook("post"))
m.istft_head.out.register_forward_hook(hook("head"))
with torch.inference_mode():
    c = torch.tensor(codes, dtype=torch.long)
    content = m.decode_token_indices(c)
    wav = m.decode(global_embedding=emb, content_token_indices=c).float().numpy()
d = {"codes": np.array(codes, dtype=np.int32), "voice": emb.numpy().astype(np.float32), "content": content.numpy().astype(np.float32), "wave": wav.astype(np.float32)}
for k, v in st.items():
    d[k] = np.ascontiguousarray(v.transpose(1, 0) if k in ("prior", "post") and v.shape[0] == 512 else v).astype(np.float32)
save_file(d, out)
print({k: v.shape for k, v in d.items()})
