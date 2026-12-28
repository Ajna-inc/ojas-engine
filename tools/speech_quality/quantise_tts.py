"""Calibrated four-bit weights for the audio-token speech models (Veena, Svara).

    quantise_tts.py seqs  <model dir> <out.pt> [--langs en,hi,...]      speech sequences of the bf16 model for the calibration sentences
    quantise_tts.py seqs  <model dir> <out.pt> --engine [--slice N]    the same sequences sampled by `ojas tts-llm` (8-bit weights), N sentences at a time
    quantise_tts.py gptq  <model dir> <seqs.pt> <out.safetensors> [--group 64]   GPTQ over all layer matrices, layer by layer
    quantise_tts.py sense <model dir> <seqs.pt> <int4.safetensors> <out.safetensors> --keep N   keep the N most sensitive units in int8
    quantise_tts.py eval  <model dir> <seqs.pt> [<int4.safetensors>|rtn|int8]  logit error against bf16 on the held-out sequences

The output holds, for each quantised matrix `<name>` (the checkpoint's tensor name without `.weight`), `<name>.q` (int8 codes
-8..7, rows x inputs) and `<name>.s` (bfloat16 scale of every 64 inputs). `ojas tts-llm --tts-quant int4 --tts-weights FILE` reads
it: a matrix group (q/k/v, o, gate+up, down of a layer) missing from the file is loaded as int8. Layers are quantised one after
the other on the activations of the already quantised layers; every matrix sees the Hessian of its own inputs.
"""
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402

SOS, EOS, SOH, EOH, SOA, EOA, EOT, BOS, BASE = 128257, 128258, 128259, 128260, 128261, 128262, 128009, 128000, 128266
DEV_EVERY = 6  # every 6th calibration sentence is held out for evaluation
UNITS = {"qkv": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], "o": ["self_attn.o_proj"],
         "gateup": ["mlp.gate_proj", "mlp.up_proj"], "down": ["mlp.down_proj"]}


def load(model_dir):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    m = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True).eval()
    return tok, m


def calib_rows(langs=None):
    rows = [json.loads(l) for l in open(lib.ROOT / "tools" / "speech_corpus" / "calibration.jsonl")]
    return [r for r in rows if not langs or r["lang"] in langs]


def prompt_ids(tok, row, veena):
    t = row["text"]
    if veena:
        return [SOH] + tok.encode(f"<spk_kavya> {t}", add_special_tokens=False) + [EOH, SOA, SOS]
    spk = lib.SVARA_VOICE[row["lang"]]
    return [BOS, SOH, tok.convert_tokens_to_ids("<|audio|>")] + tok.encode(f"{spk}: {t}", add_special_tokens=False) + [EOH, EOT, SOA, SOS]


def make_seqs_engine(model_dir, out, langs, per_slice=24):
    """Sequences sampled by the engine itself (8-bit weights, small card footprint): the prompt is built here, the sampled
    tokens come from the engine's step dump. Slices are run one after the other under the shared card lock and kept on disk."""
    import subprocess
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    veena = any(t.startswith("<spk_") for t in tok.get_added_vocab())
    rows = calib_rows(langs)
    work = Path(str(out) + ".work")
    work.mkdir(parents=True, exist_ok=True)
    seqs = []
    for a in range(0, len(rows), per_slice):
        part = rows[a:a + per_slice]
        jobs, dump = work / f"jobs{a}.jsonl", work / f"dump{a}.jsonl"
        if not dump.exists():
            with open(jobs, "w") as f:
                for i, r in enumerate(part):
                    j = {"id": r["id"], "text": r["text"], "seed": 100 + a + i}
                    if not veena:
                        j["voice"] = lib.SVARA_VOICE[r["lang"]]
                    f.write(json.dumps(j, ensure_ascii=False) + "\n")
            env = dict(os.environ, OJAS_TTS_DUMP=str(dump) + ".tmp")
            cmd = ["flock", "-s", lib.GPU_LOCK, str(lib.target_dir() / "ojas"), "tts-llm", str(model_dir), "x", "--tts-quant", "int8",
                   "--batch", str(jobs), "--out", str(work / f"wav{a}")]
            subprocess.run(cmd, env=env, check=True, stdout=subprocess.DEVNULL)
            os.replace(str(dump) + ".tmp", dump)
        gen, cur = [], None
        for line in open(dump):
            v = json.loads(line)
            if "start" in v:
                gen.append([])
            else:
                gen[-1].append(v["t"])
        assert len(gen) == len(part), (len(gen), len(part))
        for i, (r, g) in enumerate(zip(part, gen)):
            ids = prompt_ids(tok, r, veena)
            seqs.append({"id": r["id"], "dev": (a + i) % DEV_EVERY == DEV_EVERY - 1, "ids": ids + g, "prompt": len(ids)})
        print("slice", a, len(seqs), "sequences", flush=True)
    torch.save(seqs, out)
    print(len(seqs), "sequences", sum(len(s["ids"]) for s in seqs), "tokens")


def make_seqs(model_dir, out, langs):
    tok, m = load(model_dir)
    veena = any(t.startswith("<spk_") for t in tok.get_added_vocab())
    temp, top_p, rep = (0.4, 0.9, 1.05) if veena else (0.75, 0.9, 1.1)
    seqs = []
    for i, r in enumerate(calib_rows(langs)):
        ids = prompt_ids(tok, r, veena)
        mx = min(max(int(len(r["text"]) * 1.3), 16) * 7 + 21, 2800) if veena else 1200
        torch.manual_seed(100 + i)
        x = torch.tensor([ids], device="cuda")
        with torch.no_grad():
            o = m.generate(x, max_new_tokens=mx, do_sample=True, temperature=temp, top_p=top_p, repetition_penalty=rep,
                           eos_token_id=[EOS, EOA, EOT], pad_token_id=tok.pad_token_id)
        seqs.append({"id": r["id"], "dev": i % DEV_EVERY == DEV_EVERY - 1, "ids": o[0].tolist(), "prompt": len(ids)})
    torch.save(seqs, out)
    print(len(seqs), "sequences", sum(len(s["ids"]) for s in seqs), "tokens")


def gptq(W, H, group=64, block=128, damp=0.01):
    """GPTQ with symmetric four-bit groups along the inputs. Returns (codes int8, scales bf16, error) for W (rows x inputs)."""
    W = W.float().clone()
    rows, cols = W.shape
    H = H.clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += damp * torch.mean(torch.diag(H)) * torch.eye(cols, device=W.device)
    L = torch.linalg.cholesky(H)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True)
    codes = torch.zeros_like(W, dtype=torch.int8)
    scales = torch.zeros(rows, cols // group, device=W.device)
    hd = torch.diag(H)
    err_total = torch.zeros((), device=W.device)
    for i1 in range(0, cols, block):
        i2 = min(i1 + block, cols)
        W1 = W[:, i1:i2].clone()
        E1 = torch.zeros_like(W1)
        Hi = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            if (i1 + i) % group == 0:
                blk = W1[:, i:i + group]
                amax = blk.abs().amax(dim=1).clamp_min(1e-9)
                wt = hd[i1 + i:i1 + i + group]
                best = None
                for clip in (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65):
                    s = (amax * clip / 7).to(torch.bfloat16).float()
                    q = (blk / s[:, None]).round().clamp(-8, 7) * s[:, None]
                    e = (((blk - q) ** 2) * wt).sum(1)
                    if best is None:
                        best, bs = e, s
                    else:
                        better = e < best
                        best = torch.where(better, e, best)
                        bs = torch.where(better, s, bs)
                scale = bs
                scales[:, (i1 + i) // group] = scale
            w = W1[:, i]
            c = (w / scale).round().clamp(-8, 7)
            q = c * scale
            codes[:, i1 + i] = c.to(torch.int8)
            err = (w - q) / Hi[i, i]
            err_total += (((w - q) ** 2) / Hi[i, i] ** 2).sum() / 2
            W1[:, i:] -= err[:, None] @ Hi[i, i:][None, :]
            E1[:, i] = err
        W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
    return codes, scales.to(torch.bfloat16), float(err_total)


def rtn(W, group=64):
    """Round to nearest with the engine's own scale search (five clipping levels)."""
    rows, cols = W.shape
    Wg = W.float().reshape(rows, cols // group, group)
    amax = Wg.abs().amax(-1)
    best = None
    for clip in (1.0, 0.92, 0.85, 0.78, 0.7):
        s = (amax * clip / 7).to(torch.bfloat16).float().clamp_min(1e-9)
        q = (Wg / s[..., None]).round().clamp(-8, 7)
        e = ((Wg - q * s[..., None]) ** 2).sum(-1)
        if best is None:
            best, bs, bq = e, s, q
        else:
            m = e < best
            best, bs, bq = torch.where(m, e, best), torch.where(m, s, bs), torch.where(m[..., None], q, bq)
    return bq.reshape(rows, cols).to(torch.int8), bs.to(torch.bfloat16)


def dequant(codes, scales, group=64):
    r, c = codes.shape
    return (codes.float().reshape(r, c // group, group) * scales.float()[..., None]).reshape(r, c)


def run_gptq(model_dir, seqs_path, out, group, mode="gptq", max_layers=None):
    """Layer by layer. With `max_layers`, stops after that many layers and keeps the state next to `out`; running the same command
    again continues, so a long run can be cut into short card slots."""
    from safetensors.torch import save_file
    tok, m = load(model_dir)
    seqs = [s for s in torch.load(seqs_path) if not s["dev"]]
    dev = "cuda"
    state_path = Path(str(out) + ".state.pt")
    rot = m.model.rotary_emb
    if state_path.exists():
        st = torch.load(state_path)
        hs, outt, report, first = [h.to(dev) for h in st["hs"]], st["out"], st["report"], st["next"]
    else:
        # embeddings of every calibration sequence
        hs = [m.model.embed_tokens(torch.tensor([s["ids"]], device=dev)) for s in seqs]
        outt, report, first = {}, {}, 0
    pos = [torch.arange(h.shape[1], device=dev)[None] for h in hs]
    stop = len(m.model.layers) if max_layers is None else min(first + max_layers, len(m.model.layers))
    for l, layer in enumerate(m.model.layers):
        if l < first or l >= stop:
            continue
        p = f"model.layers.{l}"
        H = {}
        inputs = {"qkv": layer.self_attn.q_proj, "o": layer.self_attn.o_proj, "gateup": layer.mlp.gate_proj, "down": layer.mlp.down_proj}
        hooks = []
        for u, mod in inputs.items():
            def hook(mod_, inp, u=u):
                x = inp[0].reshape(-1, inp[0].shape[-1]).float()
                H[u] = H.get(u, 0) + x.T @ x
            hooks.append(mod.register_forward_pre_hook(hook))
        with torch.no_grad():
            for h, ps in zip(hs, pos):
                layer(h, position_ids=ps, position_embeddings=rot(h, ps))
        for k in hooks:
            k.remove()
        n_tok = sum(h.shape[1] for h in hs)
        for u, names in UNITS.items():
            mats = [getattr(layer.self_attn if "self_attn" in n else layer.mlp, n.split(".")[1]) for n in names]
            W = torch.cat([mm.weight.data for mm in mats], 0)
            if mode == "gptq":
                codes, scales, err = gptq(W, H[u] / n_tok, group)
            else:
                codes, scales = rtn(W, group)
                err = 0.0
            Wq = dequant(codes, scales, group)
            Hn = H[u] / n_tok
            d = (Wq - W.float())
            rel = float(torch.einsum("ij,jk,ik->", d, Hn, d) / torch.einsum("ij,jk,ik->", W.float(), Hn, W.float()))
            report[f"{p}.{u}"] = rel
            r0 = 0
            for n, mm in zip(names, mats):
                rows = mm.weight.shape[0]
                outt[f"{p}.{n}.q"] = codes[r0:r0 + rows].contiguous().cpu()
                outt[f"{p}.{n}.s"] = scales[r0:r0 + rows].contiguous().cpu()
                mm.weight.data = Wq[r0:r0 + rows].to(torch.bfloat16)
                r0 += rows
        del H
        with torch.no_grad():
            hs = [layer(h, position_ids=ps, position_embeddings=rot(h, ps)) for h, ps in zip(hs, pos)]
            hs = [h[0] if isinstance(h, tuple) else h for h in hs]
        print(f"layer {l}: " + " ".join(f"{u} {report[f'{p}.{u}']:.4f}" for u in UNITS), flush=True)
    if stop < len(m.model.layers):
        torch.save({"hs": [h.cpu() for h in hs], "out": outt, "report": report, "next": stop}, state_path)
        print("stopped before layer", stop)
        return
    save_file(outt, out, metadata={"group": str(group), "mode": mode, "calibration": "calibration.jsonl", "method": "gptq-g%d" % group if mode == "gptq" else "rtn-g%d" % group})
    json.dump(report, open(str(out) + ".report.json", "w"), indent=1)
    state_path.unlink(missing_ok=True)


def apply_file(m, path, keep_units=None):
    """Replace the layer matrices of `m` by the dequantised codes of the file (units not in the file stay bf16: int8 is close enough
    to bf16 that the evaluation treats them as unchanged)."""
    from safetensors import safe_open
    with safe_open(path, "pt") as f:
        names = set(f.keys())
        for l, layer in enumerate(m.model.layers):
            for u, ns in UNITS.items():
                for n in ns:
                    k = f"model.layers.{l}.{n}"
                    if f"{k}.q" in names and (keep_units is None or f"model.layers.{l}.{u}" in keep_units):
                        mod = getattr(layer.self_attn if "self_attn" in n else layer.mlp, n.split(".")[1])
                        mod.weight.data = dequant(f.get_tensor(f"{k}.q").cuda(), f.get_tensor(f"{k}.s").cuda()).to(torch.bfloat16)


def eval_model(m, seqs, base_logits=None):
    """Relative L2 of the audio logits and top-1 agreement against the bf16 model on the held-out sequences."""
    outs = []
    with torch.no_grad():
        for s in seqs:
            ids = torch.tensor([s["ids"]], device="cuda")
            lg = m(ids).logits[0, s["prompt"] - 1:-1, SOS:BASE + 7 * 4096].float()
            outs.append(lg)
    if base_logits is None:
        return outs, None
    num = sum(float(((a - b) ** 2).sum()) for a, b in zip(outs, base_logits))
    den = sum(float((b ** 2).sum()) for b in base_logits)
    agree = sum(int((a.argmax(-1) == b.argmax(-1)).sum()) for a, b in zip(outs, base_logits)) / sum(len(b) for b in base_logits)
    kl = sum(float(torch.nn.functional.kl_div(torch.log_softmax(a, -1), torch.log_softmax(b, -1), log_target=True, reduction="sum")) for a, b in zip(outs, base_logits)) / sum(len(b) for b in base_logits)
    return outs, {"rel_l2": (num / den) ** 0.5, "top1": agree, "kl": kl}


def sense(model_dir, seqs_path, int4, out, keep):
    """Sensitivity of every unit (the q/k/v, o, gate+up or down matrices of a layer): how much of the held-out KL divergence to the
    bf16 model goes away when that unit alone is put back to bf16, per stored byte. The `keep` units with the most gain per byte
    are left out of the output, which makes the loader read them as int8. The gains are kept in `<int4>.gains.json`, so a different
    `keep` is a file operation."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    gains_path = Path(str(int4) + ".gains.json")
    if gains_path.exists():
        gains = json.load(open(gains_path))
    else:
        tok, m = load(model_dir)
        dev = [s for s in torch.load(seqs_path) if s["dev"]]
        base, _ = eval_model(m, dev)
        orig = {n: p.data.clone() for n, p in m.named_parameters() if "layers" in n and "proj" in n}
        apply_file(m, int4)
        _, all4 = eval_model(m, dev, base)
        print("all int4:", all4, flush=True)
        gains = {"all4": all4}
        for l in range(len(m.model.layers)):
            for u, ns in UNITS.items():
                saved = {}
                for n in ns:
                    mod = getattr(m.model.layers[l].self_attn if "self_attn" in n else m.model.layers[l].mlp, n.split(".")[1])
                    saved[n] = mod.weight.data
                    mod.weight.data = orig[f"model.layers.{l}.{n}.weight"]
                _, r = eval_model(m, dev, base)
                gains[f"model.layers.{l}.{u}"] = all4["kl"] - r["kl"]
                for n in ns:
                    mod = getattr(m.model.layers[l].self_attn if "self_attn" in n else m.model.layers[l].mlp, n.split(".")[1])
                    mod.weight.data = saved[n]
            print(f"layer {l}", {u: round(gains[f'model.layers.{l}.{u}'], 4) for u in UNITS}, flush=True)
        json.dump(gains, open(gains_path, "w"), indent=1)
    units = {k: v for k, v in gains.items() if k != "all4"}
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(model_dir)
    d, inter = cfg.hidden_size, cfg.intermediate_size
    kv = cfg.num_key_value_heads * (d // cfg.num_attention_heads)
    size = {"qkv": (d + 2 * kv) * d, "o": d * d, "gateup": 2 * inter * d, "down": d * inter}
    ranked = sorted(units, key=lambda k: -units[k] / size[k.rsplit(".", 1)[1]])
    drop = set(ranked[:keep])
    json.dump({"int8_units": sorted(drop), "keep": keep}, open(str(out) + ".sense.json", "w"), indent=1)
    t = {}
    with safe_open(int4, "pt") as f:
        for k in f.keys():
            base_k = k.rsplit(".", 1)[0]
            unit = next(f"{base_k.rsplit('.', 2)[0]}.{u}" for u, ns in UNITS.items() if any(base_k.endswith(n) for n in ns))
            if unit not in drop:
                t[k] = f.get_tensor(k)
        meta = dict(f.metadata() or {})
    meta["int8_units"] = str(keep)
    meta["method"] = meta.get("method", "gptq") + f"+sense{keep}"
    save_file(t, out, metadata=meta)
    print("kept in int8:", len(drop), "of", len(units), "units;", sum(size[k.rsplit('.', 1)[1]] for k in drop) / 1e6, "M weights")


def evaluate(model_dir, seqs_path, which):
    tok, m = load(model_dir)
    dev = [s for s in torch.load(seqs_path) if s["dev"]]
    base, _ = eval_model(m, dev)
    if which == "int8":
        # the engine's own 8-bit rounding: a scale per 128 inputs, round to nearest
        for layer in m.model.layers:
            for n in sum(UNITS.values(), []):
                mod = getattr(layer.self_attn if "self_attn" in n else layer.mlp, n.split(".")[1])
                w = mod.weight.data.float()
                g = w.reshape(w.shape[0], -1, 128)
                sc = (g.abs().amax(-1, keepdim=True) / 127).clamp_min(1e-9)
                mod.weight.data = ((g / sc).round().clamp(-127, 127) * sc).reshape(w.shape).to(torch.bfloat16)
    elif which == "rtn":
        for l, layer in enumerate(m.model.layers):
            for n in sum(UNITS.values(), []):
                mod = getattr(layer.self_attn if "self_attn" in n else layer.mlp, n.split(".")[1])
                c, s = rtn(mod.weight.data)
                mod.weight.data = dequant(c, s).to(torch.bfloat16)
    else:
        apply_file(m, which)
    print(which, eval_model(m, dev, base)[1])


if __name__ == "__main__":
    a = sys.argv[1:]
    flag = lambda f, d=None: a[a.index(f) + 1] if f in a else d
    if a[0] == "seqs":
        langs = flag("--langs").split(",") if flag("--langs") else None
        if "--engine" in a:
            make_seqs_engine(a[1], a[2], langs, int(flag("--slice", 24)))
        else:
            make_seqs(a[1], a[2], langs)
    elif a[0] == "gptq":
        run_gptq(a[1], a[2], a[3], int(flag("--group", 64)), flag("--mode", "gptq"), int(flag("--max-layers")) if flag("--max-layers") else None)
    elif a[0] == "sense":
        sense(a[1], a[2], a[3], a[4], int(flag("--keep", 0)))
    elif a[0] == "eval":
        evaluate(a[1], a[2], a[3])
