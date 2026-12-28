"""Generation, transcription and bookkeeping shared by the speech quality gate and its helpers."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CORPUS = ROOT / "tools" / "speech_corpus" / "corpus.jsonl"
CACHE = Path(os.environ.get("OJAS_SPEECH_CACHE", Path.home() / "ajna-cs" / "speech-quality-cache"))
TTS_DIR = Path(os.environ.get("OJAS_TTS_MODELS", "/media/vinay/Seagate Bac/ojas-models/tts"))
STT_DIR = Path(os.environ.get("OJAS_STT_MODELS", "/media/vinay/Seagate Bac/ojas-models/stt"))
KOKORO_DIR = Path(os.environ.get("OJAS_KOKORO_DIR", Path.home() / "ajna-cs" / "tts-dl" / "model"))
PY = os.environ.get("OJAS_SPEECH_PY", str(Path.home() / "ajna-cs" / "tts-venv" / "bin" / "python"))
GPU_LOCK = "/tmp/ojas-gpu.lock"
HDD_LOCK = "/tmp/ojas-hdd.lock"

MODEL_DIRS = {"rumik": TTS_DIR / "indic-candidates" / "rumik-oss-1", "indic-mio": TTS_DIR / "indic-candidates" / "indic-mio", "veena": TTS_DIR / "veena", "svara": TTS_DIR / "svara-tts-v1", "kokoro": KOKORO_DIR}
SNAC = TTS_DIR / "snac_24khz"
# calibrated four-bit packs of the shipped settings (see docs/TTS_CALIBRATED_INT4.md)
CAL_DIR = Path(os.environ.get("OJAS_CAL_MODELS", TTS_DIR.parent / "calibrated"))
SVARA_VOICE = {"en": "English (Indian) (Female)", "hi": "Hindi (Female)", "hinglish": "Hindi (Female)", "mr": "Marathi (Female)",
               "bn": "Bengali (Female)", "ta": "Tamil (Female)", "te": "Telugu (Female)"}
REF_SEEDS = [1, 2, 3, 4]
# OJAS_TEST_SEEDS=11,12,13 draws the engine's clips with other seeds (how much a verdict moves with the draw)
TEST_SEEDS = [int(x) for x in os.environ.get("OJAS_TEST_SEEDS", "1,2,3").split(",")]


def target_dir():
    t = os.environ.get("CARGO_TARGET_DIR")
    for c in ([Path(t) / "release"] if t else []) + [ROOT / "target" / "release", Path.home() / "ajna-cs" / "speech-quality-target" / "release"]:
        if (c / "ojas").exists():
            return c
    sys.exit("no ojas binary: build with `cargo build --release -p ojas-cli --features cuda -p ojas-cuda --example stt_batch`")


def corpus():
    return [json.loads(l) for l in open(CORPUS) if l.strip()]


def asr_lang(row):
    t = row["text"]
    if row["lang"] in ("mr", "bn", "ta", "te", "en"):
        return row["lang"]
    return "hi" if any("\u0900" <= c <= "\u097f" for c in t) else "en"


def score_lang(row):
    """The language the text is normalised and scored in."""
    return "en" if asr_lang(row) == "en" else "hi" if row["lang"] in ("hi", "hinglish") else row["lang"]


def run(cmd, env=None, lock=True, log=None, quiet=True):
    """Run a command that uses the card under the shared card lock; returns stdout."""
    e = dict(os.environ)
    e.update(env or {})
    if lock:
        cmd = ["flock", "-s", GPU_LOCK] + cmd
    p = subprocess.run(cmd, env=e, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if log:
        Path(log).write_text(p.stderr[-20000:])
    if p.returncode != 0:
        sys.exit(f"command failed ({p.returncode}): {' '.join(cmd[:6])}\n{p.stderr[-3000:]}")
    return p.stdout


def json_lines(text):
    return [json.loads(l) for l in text.splitlines() if l.startswith("{")]


def write_jobs(path, jobs):
    with open(path, "w") as f:
        for j in jobs:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")


def make_jobs(model, rows, seeds):
    jobs = []
    for r in rows:
        for s in seeds:
            j = {"id": f"{r['id']}_s{s}", "text": r["text"], "seed": s}
            if model == "svara":
                j["voice"] = SVARA_VOICE[r["lang"]]
            elif model == "veena":
                j["voice"] = "kavya"
            elif model == "rumik":
                j["voice"] = "ira"
            jobs.append(j)
    return jobs


def gen_ojas(model, jobs, outdir, quant=None, weights=None, env=None, extra=None, driver="vendor", resume=False):
    """Speak `jobs` with the engine: one process, one load. Returns the per-clip statistics by job id. With `resume` the
    statistics of finished clips are kept in `stats.jsonl` and only the others are spoken, so a stopped run goes on."""
    d = target_dir()
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    sj = outdir / "stats.jsonl"
    have = {}
    if resume and sj.exists():
        have = {s["id"]: s for s in json_lines(sj.read_text()) if (outdir / f"{s['id']}.wav").exists()}
    pending = [j for j in jobs if j["id"] not in have]
    if not pending:
        return have
    if resume and len(pending) > 30:
        # slices of thirty clips, the card lock released between them
        for i in range(0, len(pending), 30):
            have.update(gen_ojas_slice(model, pending[i:i + 30], outdir, quant, weights, env, extra, driver, sj))
        return have
    return {**have, **gen_ojas_slice(model, pending, outdir, quant, weights, env, extra, driver, sj if resume else None)}


def gen_ojas_slice(model, pending, outdir, quant, weights, env, extra, driver, sj):
    d = target_dir()
    exe = os.environ.get("OJAS_BIN") or str(d / "ojas")  # OJAS_BIN: the engine binary to test, when it is not the one of the target dir
    jf = outdir / "jobs.jsonl"
    write_jobs(jf, pending)
    e = dict(env or {})
    if driver == "own":
        e["OJAS_CUDA_DRIVER"] = "own"
    if model == "kokoro":
        cmd = [exe, "tts", str(MODEL_DIRS["kokoro"]), "--tts-device", "cuda", "--batch", str(jf), "--out", str(outdir)]
    elif model == "indic-mio":
        # the MioCodec folder is found beside the model collection
        cmd = [exe, "tts-llm", str(MODEL_DIRS[model]), "--batch", str(jf), "--out", str(outdir), "--tts-quant", quant or "bf16"]
    elif model == "rumik":
        # the Mimi codec is the one bundled with the checkpoint
        cmd = [exe, "tts-llm", str(MODEL_DIRS[model]), "--batch", str(jf), "--out", str(outdir), "--tts-quant", quant or "bf16"]
    else:
        cmd = [exe, "tts-llm", str(MODEL_DIRS[model]), "--snac", str(SNAC), "--batch", str(jf), "--out", str(outdir), "--tts-quant", quant or "bf16"]
        if weights:
            cmd += ["--tts-weights", str(weights)]
    cmd += extra or []
    out = run(cmd, env=e, log=outdir / "stderr.log")
    got = {s["id"]: s for s in json_lines(out)}
    if sj:
        with open(sj, "a") as f:
            for s in got.values():
                f.write(json.dumps(s) + "\n")
    return got


def gen_reference(model, jobs, outdir):
    """The models' own PyTorch pipeline over `jobs`."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    jf = outdir / "jobs.jsonl"
    write_jobs(jf, jobs)
    env = {"OJAS_REF_BUDGET_S": os.environ.get("OJAS_REF_BUDGET_S", "150"), "HF_HOME": str(TTS_DIR / ".hf-cache"), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_VERBOSITY": "error", "TOKENIZERS_PARALLELISM": "false"}
    script = str(HERE / "ref_tts.py")
    if model == "kokoro":
        cmd = [PY, script, "kokoro", str(MODEL_DIRS["kokoro"]), str(jf), str(outdir)]
    elif model in ("rumik", "indic-mio"):
        cmd = [PY, script, "mio" if model == "indic-mio" else "rumik", str(MODEL_DIRS[model]), str(jf), str(outdir)]
    else:
        cmd = [PY, script, "llm", str(MODEL_DIRS[model]), str(SNAC), str(jf), str(outdir)]
    # slices of about three minutes, the card released in between, until every clip has been made
    while True:
        out = run(["flock", GPU_LOCK, "flock", HDD_LOCK] + cmd, env=env, lock=False, log=outdir / "stderr.log")
        got = {s["id"]: s for s in json_lines(out)}
        if all(j["id"] in got for j in jobs):
            return got
        time.sleep(20)


def read_wav(path):
    a, sr = sf.read(path, dtype="float64")
    return (a.mean(axis=1) if a.ndim > 1 else a), sr


def to_f32_16k(wav, out):
    from metrics import resample
    a, sr = read_wav(wav)
    np.asarray(resample(a, sr, 16000), dtype="<f4").tofile(out)


def transcribe(items, workdir, model=None, env=None):
    """ASR with the engine's own Whisper large-v3-turbo on the card. `items` is a list of dicts with id, file (.f32),
    lang ('auto' to detect) and timestamps; returns the answer by id."""
    d = target_dir()
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    jf = workdir / "stt_jobs.jsonl"
    write_jobs(jf, items)
    model = model or str(STT_DIR / "whisper-large-v3-turbo-f32.gguf")
    out = run(["flock", HDD_LOCK, str(d / "examples" / "stt_batch"), model, str(jf)] if False else [str(d / "examples" / "stt_batch"), model, str(jf)], env=env, log=workdir / "stt_stderr.log")
    return {s["id"]: s for s in json_lines(out)}


def asr_wavs(wav_dir, ids_langs, workdir, env=None):
    """Transcribe the wavs `<id>.wav` of `wav_dir`; `ids_langs` maps id to the language code."""
    wd = Path(workdir)
    (wd / "f32").mkdir(parents=True, exist_ok=True)
    items = []
    for i, lang in ids_langs.items():
        f = wd / "f32" / f"{i}.f32"
        to_f32_16k(Path(wav_dir) / f"{i}.wav", f)
        items.append({"id": i, "file": str(f), "lang": lang})
    return transcribe(items, wd, env=env)


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def card_note():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    except Exception:
        out = "unknown"
    return out


def xid_count():
    try:
        out = subprocess.run("journalctl -k --no-pager --since '2026-12-27 00:00' | grep -c Xid", shell=True, capture_output=True, text=True).stdout.strip()
        return int(out or 0)
    except Exception:
        return -1
