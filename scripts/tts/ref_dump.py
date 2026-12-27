"""Run the reference Kokoro model on one phoneme string with its random sources
switched off, and write every stage's output to a safetensors file for the Rust golden tests.
usage: ref_dump.py <model_dir> <voice> <phonemes-file> <out.safetensors> [device]"""
import sys, json, torch
from safetensors.torch import save_file
from kokoro import KModel
import kokoro.istftnet as I

mdir, voice, pfile, out = sys.argv[1:5]
dev = sys.argv[5] if len(sys.argv) > 5 else "cpu"
# The two random sources are replaced by fixed arrays that are also written to the dump, so a
# run of the host or CUDA code can use the same numbers. (With both off, the excitation is
# constant in unvoiced stretches and the STFT angles there are rounding noise.)
gen_ = torch.Generator().manual_seed(1234)
RINI = torch.rand(1, 9, generator=gen_); RINI[:, 0] = 0
RSINE = {}
def _rand(*a, **k): return RINI.clone()
def _randn_like(t, **k):
    if t.numel() not in RSINE: RSINE[t.numel()] = torch.randn(t.shape, generator=gen_)
    return RSINE[t.numel()].clone() if t.dim() == 3 and t.shape[-1] == 9 else torch.zeros_like(t)
torch.rand = _rand
torch.randn_like = _randn_like

m = KModel(repo_id="hexgrad/Kokoro-82M", config=f"{mdir}/config.json", model=f"{mdir}/kokoro-v1_0.pth").to(dev).eval()
ph = open(pfile, encoding="utf-8").read().strip()
ids = [m.vocab[c] for c in ph if c in m.vocab]
ids = torch.LongTensor([[0, *ids, 0]]).to(dev)
voices = torch.load(f"{mdir}/voices/{voice}.pt", weights_only=True)
ref_s = voices[len(ids[0]) - 3].to(dev)
R = {}
def put(k, t): R[k] = t.detach().float().cpu().contiguous()
with torch.no_grad():
    T = ids.shape[1]
    il = torch.full((1,), T, dtype=torch.long, device=dev)
    tm = torch.gt(torch.arange(T).unsqueeze(0).to(dev) + 1, il.unsqueeze(1))
    bert = m.bert(ids, attention_mask=(~tm).int()); put("bert", bert)
    d_en = m.bert_encoder(bert).transpose(-1, -2); put("d_en", d_en)
    s = ref_s[:, 128:]
    d = m.predictor.text_encoder(d_en, s, il, tm); put("d", d)
    x, _ = m.predictor.lstm(d); put("dur_lstm", x)
    duration = torch.sigmoid(m.predictor.duration_proj(x)).sum(-1) / 1.0; put("duration", duration)
    pred_dur = torch.round(duration).clamp(min=1).long().squeeze(); put("pred_dur", pred_dur)
    idx = torch.repeat_interleave(torch.arange(T, device=dev), pred_dur)
    aln = torch.zeros((T, idx.shape[0]), device=dev); aln[idx, torch.arange(idx.shape[0])] = 1
    en = d.transpose(-1, -2) @ aln.unsqueeze(0); put("en", en)
    sh, _ = m.predictor.shared(en.transpose(-1, -2)); put("shared", sh)
    F0, N = m.predictor.F0Ntrain(en, s); put("F0", F0); put("N", N)
    t_en = m.text_encoder(ids, il, tm); put("t_en", t_en)
    asr = t_en @ aln.unsqueeze(0); put("asr", asr)
    dec = m.decoder
    f0c = dec.F0_conv(F0.unsqueeze(1)); nc = dec.N_conv(N.unsqueeze(1))
    x = torch.cat([asr, f0c, nc], 1)
    x = dec.encode(x, ref_s[:, :128]); put("dec_encode", x)
    ar = dec.asr_res(asr); res = True
    for b in dec.decode:
        if res: x = torch.cat([x, ar, f0c, nc], 1)
        x = b(x, ref_s[:, :128])
        if b.upsample_type != "none": res = False
    put("dec_decode", x)
    gen = dec.generator
    f0u = gen.f0_upsamp(F0[:, None]).transpose(1, 2)
    har_source, _, _ = gen.m_source(f0u)
    har_source = har_source.transpose(1, 2).squeeze(1); put("har_source", har_source)
    spec, pha = gen.stft.transform(har_source); put("har", torch.cat([spec, pha], 1))
    post = {}
    gen.conv_post.register_forward_hook(lambda mod, i, o: post.__setitem__("x", o))
    for i in range(2):
        for nm, mod in (("noise_convs", gen.noise_convs[i]), ("noise_res", gen.noise_res[i]), ("ups", gen.ups[i]), ("res0", gen.resblocks[3 * i])):
            mod.register_forward_hook(lambda m_, a_, o_, key=f"gen{i}_{nm}": post.__setitem__(key, o_))
    audio = gen(x, ref_s[:, :128], F0); put("audio", audio.squeeze()); put("conv_post", post["x"])
    for k_, v_ in post.items():
        if k_ != "x": put(k_, v_)
    put("ref_s", ref_s); put("ids", ids.float()); put("noise_ini", RINI.reshape(-1))
    put("noise_sine", next(iter(RSINE.values())).reshape(-1))
save_file(R, out)
print("T", T, "frames", int(pred_dur.sum()), "samples", audio.numel())
