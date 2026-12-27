"""Engine timing of Indic-Mio: warm medians (OJAS_TTS_REPEAT), the card memory the process holds, and the cold start from the disk.

    bench_engine.py BIN QUANT [--cold] TEXT...
"""
import os, re, subprocess, sys, threading, time
binp, quant = sys.argv[1], sys.argv[2]
cold = "--cold" in sys.argv
texts = [t for t in sys.argv[3:] if t != "--cold"]
M = "/media/vinay/Seagate Bac/ojas-models/tts/indic-candidates/indic-mio"
C = "/media/vinay/Seagate Bac/ojas-models/tts/codecs/miocodec-25hz-24khz"
ev = os.path.join(os.path.dirname(__file__), "..", "speech_bench", "evict.py")

def peak_mb(pid, stop, out):
    best = 0
    while not stop.is_set():
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        for l in r.splitlines():
            p, m = [x.strip() for x in l.split(",")]
            if int(p) == pid: best = max(best, int(m))
        time.sleep(0.2)
    out.append(best)

for text in texts:
    if cold:
        subprocess.run([sys.executable, ev, M + "/model.safetensors", C + "/model.safetensors"])
    env = dict(os.environ, OJAS_TTS_REPEAT="0" if cold else "6")
    t = time.time()
    p = subprocess.Popen([binp, "tts-llm", M, text, "--tts-quant", quant, "--out", "/tmp/bench_mio.wav"], env=env, stderr=subprocess.PIPE, text=True)
    stop, out = threading.Event(), []
    th = threading.Thread(target=peak_mb, args=(p.pid, stop, out)); th.start()
    err = p.communicate()[1]
    stop.set(); th.join()
    wall = time.time() - t
    lines = [l for l in err.splitlines() if l.startswith("tts-llm")]
    print(f"[{quant}{' cold' if cold else ''}] '{text[:24]}' process wall {wall:.2f} s, card peak {out[0]} MB\n   " + "\n   ".join(lines), flush=True)
