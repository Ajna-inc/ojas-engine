"""The models' own PyTorch pipelines, run over a jobs file: the reference the speech quality gate compares with.

    ref_tts.py kokoro <model dir> <jobs.jsonl> <out dir>
    ref_tts.py llm <model dir> <snac dir> <jobs.jsonl> <out dir>
    ref_tts.py mio <indic-mio dir> <jobs.jsonl> <out dir>

Jobs are the lines `{"id", "text", "seed", "voice", "lang"}`. Kokoro runs `KPipeline` and `KModel`; the audio-token
models run transformers `generate` in bfloat16 with sampling at the model card's settings, the codes decoded by
the `snac` package. One JSON line per clip is printed (seconds of audio, tokens, whether the token limit was hit).
"""
import json, os, sys, time
import numpy as np
import soundfile as sf
import torch

SOS, EOS, SOH, EOH, SOA, EOA, EOT, BOS = 128257, 128258, 128259, 128260, 128261, 128262, 128009, 128000
BASE = 128266


T0 = time.time()
BUDGET = float(os.environ.get("OJAS_REF_BUDGET_S", "0"))


def out_of_time():
    """True once a slice of the run has used its budget: the caller starts it again, so the card is free in between."""
    return BUDGET > 0 and time.time() - T0 > BUDGET


def jobs(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def done(out, j):
    """The statistics of a clip made by an earlier run, or None: runs resume where they stopped."""
    p = f"{out}/{j['id']}.json"
    return json.load(open(p)) if os.path.exists(p) and os.path.exists(f"{out}/{j['id']}.wav") else None


def emit(out, rec):
    json.dump(rec, open(f"{out}/{rec['id']}.json", "w"))
    print(json.dumps(rec), flush=True)


def kokoro(model_dir, jobs_path, out):
    from kokoro import KPipeline, KModel
    m = KModel(repo_id="hexgrad/Kokoro-82M", config=f"{model_dir}/config.json", model=f"{model_dir}/kokoro-v1_0.pth").to("cuda").eval()
    p = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", model=m)
    voice = f"{model_dir}/voices/af_heart.pt"
    os.makedirs(out, exist_ok=True)
    for j in jobs(jobs_path):
        if out_of_time():
            return
        if (old := done(out, j)):
            print(json.dumps(old), flush=True)
            continue
        t = time.time()
        with torch.no_grad():
            parts = [a.cpu().numpy() for _, _, a in p(j["text"], voice=voice, speed=1)]
        a = np.concatenate(parts) if parts else np.zeros(0, np.float32)
        sf.write(f"{out}/{j['id']}.wav", a, 24000, subtype="PCM_16")
        emit(out, {"id": j["id"], "audio_s": len(a) / 24000, "pieces": len(parts), "total_s": time.time() - t})


def llm(model_dir, snac_dir, jobs_path, out):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from snac import SNAC
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True).eval()
    snac = SNAC.from_pretrained(snac_dir).eval().cuda()
    veena = any(t.startswith("<spk_") for t in tok.get_added_vocab())
    temp, top_p, rep = (0.4, 0.9, 1.05) if veena else (0.75, 0.9, 1.1)
    audio_tok = tok.convert_tokens_to_ids("<|audio|>")
    os.makedirs(out, exist_ok=True)
    for j in jobs(jobs_path):
        if out_of_time():
            return
        if (old := done(out, j)):
            print(json.dumps(old), flush=True)
            continue
        text = j["text"]
        if veena:
            spk = j.get("voice") or "kavya"
            ids = [SOH] + tok.encode(f"<spk_{spk}> {text}", add_special_tokens=False) + [EOH, SOA, SOS]
            mx = min(max(int(len(text) * 1.3), 16) * 7 + 21, 2800)
        else:
            lang, voice = j.get("lang"), j.get("voice")
            spk = f"{lang} ({voice})" if lang and voice else voice or (f"{lang} (Female)" if lang else "Hindi (Female)")
            ids = [BOS, SOH, audio_tok] + tok.encode(f"{spk}: {text}", add_special_tokens=False) + [EOH, EOT, SOA, SOS]
            mx = 2048
        torch.manual_seed(int(j.get("seed", 1)))
        t = time.time()
        x = torch.tensor([ids], device="cuda")
        with torch.no_grad():
            o = model.generate(x, max_new_tokens=mx, do_sample=True, temperature=temp, top_p=top_p, repetition_penalty=rep,
                               eos_token_id=[EOS, EOA, EOT], pad_token_id=tok.pad_token_id)
        g = o[0][x.shape[1]:].tolist()
        c = [v for v in g if BASE <= v < BASE + 7 * 4096]
        c = c[: len(c) // 7 * 7]
        lv = [[], [], []]
        for i in range(0, len(c), 7):
            f = c[i:i + 7]
            d = lambda k: f[k] - (BASE + k * 4096)
            lv[0].append(d(0)); lv[1] += [d(1), d(4)]; lv[2] += [d(2), d(3), d(5), d(6)]
        if lv[0]:
            with torch.no_grad():
                a = snac.decode([torch.tensor([v]).cuda() for v in lv]).flatten().cpu().numpy()
        else:
            a = np.zeros(0, np.float32)
        sf.write(f"{out}/{j['id']}.wav", a, 24000, subtype="PCM_16")
        emit(out, {"id": j["id"], "seed": j.get("seed", 1), "audio_s": len(a) / 24000, "tokens": len(g), "max_tokens": mx,
                   "hit_max": len(g) >= mx, "total_s": time.time() - t})


def rumik(model_dir, jobs_path, out):
    """Rumik-OSS-1 (CC BY-NC 4.0, evaluation use): `generate_audio` in bfloat16 at the model card's sampling settings
    (temperature 0.8, top-k 30), the frames decoded by the bundled Mimi codec."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, MimiModel
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True, dtype=torch.bfloat16).eval().cuda()
    mimi = MimiModel.from_pretrained(f"{model_dir}/codec", dtype=torch.bfloat16).eval().cuda()
    os.makedirs(out, exist_ok=True)
    for j in jobs(jobs_path):
        if out_of_time():
            return
        if (old := done(out, j)):
            print(json.dumps(old), flush=True)
            continue
        spk = (j.get("voice") or "ira").capitalize()
        ids = tok(f"<text>{spk}: {j['text']}<audio>", return_tensors="pt").to("cuda")
        mx = min(2048, 4096 - ids.input_ids.shape[1] - 8)
        torch.manual_seed(int(j.get("seed", 1)))
        t = time.time()
        with torch.no_grad():
            o = model.generate_audio(**ids, max_new_tokens=mx, min_new_tokens=8, temperature=0.8, top_k=30, do_sample=True)
        toks = o[0].tolist()[ids.input_ids.shape[1]:]
        try:
            codes = model.audio_tokens_to_codes(toks)
            with torch.no_grad():
                a = mimi.decode(codes.cuda()).audio_values[0, 0].float().cpu().numpy()
        except ValueError:
            a = np.zeros(0, np.float32)
        sf.write(f"{out}/{j['id']}.wav", a, 24000, subtype="PCM_16")
        emit(out, {"id": j["id"], "seed": j.get("seed", 1), "audio_s": len(a) / 24000, "tokens": len(toks), "max_tokens": mx,
                   "hit_max": len(toks) >= mx, "total_s": time.time() - t})


def mio(model_dir, jobs_path, out):
    """Indic-Mio: transformers `generate` in bfloat16 at the model card's settings (temperature 0.9, top-p 0.9), the codes
    decoded by the MioCodec reference package on the host in float32 with the built-in voice `sample1`."""
    import pathlib
    from transformers import AutoModelForCausalLM, AutoTokenizer
    here = pathlib.Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parent / "indic_mio"))
    import ref_codec
    voices = json.load(open(here.parent.parent / "crates" / "ojas-cpu" / "src" / "miocodec_voices.json"))
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).eval().cuda()
    codec, _ = ref_codec.load()
    off = 151669
    os.makedirs(out, exist_ok=True)
    for j in jobs(jobs_path):
        if out_of_time():
            return
        if (old := done(out, j)):
            print(json.dumps(old), flush=True)
            continue
        p = tok.apply_chat_template([{"role": "user", "content": j["text"]}], tokenize=False, add_generation_prompt=True)
        x = tok(p, return_tensors="pt").input_ids.cuda()
        mx = 1024
        torch.manual_seed(int(j.get("seed", 1)))
        t = time.time()
        with torch.no_grad():
            o = model.generate(x, max_new_tokens=mx, do_sample=True, temperature=0.9, top_p=0.9)
        g = o[0][x.shape[1]:].tolist()
        codes = [v - off for v in g if off <= v < off + 12800]
        if codes:
            with torch.no_grad():
                a = codec.decode(global_embedding=torch.tensor(voices[j.get("voice") or "sample1"]), content_token_indices=torch.tensor(codes)).float().numpy()
        else:
            a = np.zeros(0, np.float32)
        sf.write(f"{out}/{j['id']}.wav", a, 24000, subtype="PCM_16")
        emit(out, {"id": j["id"], "seed": j.get("seed", 1), "audio_s": len(a) / 24000, "tokens": len(g), "max_tokens": mx,
                   "hit_max": len(g) >= mx, "total_s": time.time() - t})


if __name__ == "__main__":
    if sys.argv[1] == "mio":
        mio(*sys.argv[2:5])
    elif sys.argv[1] == "rumik":
        rumik(*sys.argv[2:5])
    elif sys.argv[1] == "kokoro":
        kokoro(*sys.argv[2:5])
    else:
        llm(*sys.argv[2:6])
