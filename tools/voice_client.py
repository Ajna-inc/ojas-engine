#!/usr/bin/env python3
"""Test client for `GET /v1/voice`: streams a WAV to the server in real time as phone-quality
audio (band-limited, noisy, 8-bit companded), records when things happen and saves the reply.

  voice_client.py --port 8330 --wav q.wav --turns 6 --out replies/
  voice_client.py --port 8330 --wav q.wav --interrupt-wav other.wav --interrupt-after-ms 700

Needs numpy; the WebSocket framing is written out here (no websockets package)."""
import argparse, base64, json, os, socket, struct, sys, threading, time, wave
import numpy as np

FRAME_MS = 20


def read_wav(path):
    with wave.open(path, "rb") as w:
        rate, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    assert width == 2, "16-bit WAV only"
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, rate


def resample(x, a, b):
    if a == b:
        return x
    n = int(round(len(x) * b / a))
    # band-limit before decimation by an FFT low-pass at just under the new Nyquist
    if b < a:
        X = np.fft.rfft(x)
        f = np.fft.rfftfreq(len(x), 1.0 / a)
        X[f > 0.45 * b] = 0
        x = np.fft.irfft(X, len(x))
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def phone(x, rate, snr_db, rng):
    """Telephone band (300 to 3400 Hz), noise at `snr_db`, mu-law at 8 bits."""
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1.0 / rate)
    X[(f < 300) | (f > 3400)] = 0
    y = np.fft.irfft(X, len(x)).astype(np.float32)
    p = float(np.sqrt(np.mean(y ** 2))) + 1e-9
    if snr_db is not None:
        y = y + rng.standard_normal(len(y)).astype(np.float32) * p / (10 ** (snr_db / 20))
    y = np.clip(y, -1, 1)
    mu = 255.0
    c = np.sign(y) * np.log1p(mu * np.abs(y)) / np.log1p(mu)
    c = np.round(c * 127) / 127
    return (np.sign(c) * ((1 + mu) ** np.abs(c) - 1) / mu).astype(np.float32)


def noise(ms, rate, level, rng):
    return (rng.standard_normal(int(rate * ms / 1000)) * level).astype(np.float32)


def pcm(x):
    return (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()


class Ws:
    def __init__(self, host, port):
        self.s = socket.create_connection((host, port))
        self.s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        key = base64.b64encode(os.urandom(16)).decode()
        self.s.sendall((f"GET /v1/voice HTTP/1.1\r\nHost: {host}:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                        f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            d = self.s.recv(4096)
            if not d:
                raise RuntimeError("closed during the handshake")
            buf += d
        head, self.buf = buf.split(b"\r\n\r\n", 1)
        if b" 101 " not in head.split(b"\r\n")[0]:
            raise RuntimeError(head.decode(errors="replace"))
        self.lock = threading.Lock()

    def send(self, op, payload):
        mask = os.urandom(4)
        n = len(payload)
        h = bytes([0x80 | op])
        h += bytes([0x80 | n]) if n < 126 else (bytes([0x80 | 126]) + struct.pack(">H", n) if n < 65536 else bytes([0x80 | 127]) + struct.pack(">Q", n))
        m = np.frombuffer(payload, dtype=np.uint8) ^ np.resize(np.frombuffer(mask, dtype=np.uint8), n) if n else b""
        with self.lock:
            self.s.sendall(h + mask + (m.tobytes() if n else b""))

    def need(self, n):
        while len(self.buf) < n:
            d = self.s.recv(65536)
            if not d:
                raise EOFError
            self.buf += d
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def recv(self):
        b0, b1 = self.need(2)
        n = b1 & 0x7F
        if n == 126:
            n = struct.unpack(">H", self.need(2))[0]
        elif n == 127:
            n = struct.unpack(">Q", self.need(8))[0]
        return b0 & 0x0F, self.need(n)


class Log:
    def __init__(self):
        self.t0 = time.perf_counter()
        self.events = []   # (t, dict)
        self.audio = []    # (t, bytes)
        self.lock = threading.Lock()
        self.closed = False

    def now(self):
        return time.perf_counter() - self.t0


def listen(ws, log):
    try:
        while True:
            op, data = ws.recv()
            t = log.now()
            with log.lock:
                if op == 2:
                    log.audio.append((t, data))
                elif op == 1:
                    log.events.append((t, json.loads(data)))
                elif op == 8:
                    break
                elif op == 9:
                    ws.send(10, data)
    except (EOFError, OSError):
        pass
    log.closed = True


def stream(ws, log, samples, rate, rng, level, label=""):
    """Send `samples` in real time, 20 ms frames; the time the last frame was sent."""
    n = rate * FRAME_MS // 1000
    start = time.perf_counter()
    sent = None
    for i in range(0, len(samples), n):
        frame = samples[i:i + n]
        due = start + (i / rate)
        d = due - time.perf_counter()
        if d > 0:
            time.sleep(d)
        ws.send(2, pcm(frame))
        sent = log.now()
    return sent


def events_of(log, kind, since=0.0):
    with log.lock:
        return [(t, e) for t, e in log.events if e.get("type") == kind and t >= since]


def save_wav(path, data, rate=24000):
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
        w.writeframes(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8330)
    ap.add_argument("--wav", required=True)
    ap.add_argument("--rate", type=int, default=8000, choices=[8000, 16000])
    ap.add_argument("--snr", type=float, default=25.0, help="dB, none to leave clean")
    ap.add_argument("--turns", type=int, default=1)
    ap.add_argument("--tail-ms", type=int, default=2500, help="silence sent after the speech while waiting for the reply")
    ap.add_argument("--lead-ms", type=int, default=300)
    ap.add_argument("--silence-ms", type=int, default=None)
    ap.add_argument("--early-ms", type=int, default=None)
    ap.add_argument("--system", default=None)
    ap.add_argument("--voice", default=None)
    ap.add_argument("--language", default=None)
    ap.add_argument("--stt-language", default=None)
    ap.add_argument("--clean", action="store_true", help="skip the phone filter")
    ap.add_argument("--interrupt-wav", default=None)
    ap.add_argument("--interrupt-after-ms", type=int, default=800, help="after the first reply byte")
    ap.add_argument("--end-message", action="store_true", help="send end_of_speech instead of waiting for silence")
    ap.add_argument("--out", default=None)
    ap.add_argument("--start-ms", type=int, default=None, help="speech that opens an utterance (and interrupts a reply)")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    def prep(path):
        x, r = read_wav(path)
        x = resample(x, r, a.rate)
        x = x / (np.max(np.abs(x)) + 1e-9) * 0.5
        return x if a.clean else phone(x, a.rate, a.snr, rng)

    fr = a.rate * FRAME_MS // 1000
    speech = prep(a.wav)
    # where the speech really ends: the last 20 ms frame with energy, before the file's own silence
    clean, cr = read_wav(a.wav)
    clean = resample(clean, cr, a.rate)
    clean = clean / (np.max(np.abs(clean)) + 1e-9) * 0.5
    loud = [i for i in range(0, len(clean) - fr, fr) if float(np.sqrt(np.mean(clean[i:i + fr] ** 2))) > 0.015]
    speech_tail_s = (len(clean) - (loud[-1] + fr)) / a.rate if loud else 0.0
    other = None
    if a.interrupt_wav:
        x, r = read_wav(a.interrupt_wav)
        x = resample(x, r, a.rate)
        x = x / (np.max(np.abs(x)) + 1e-9) * 0.5
        # the interrupting speech starts at its first loud frame: cut the file's own lead-in silence
        lead = next((i for i in range(0, len(x) - fr, fr) if float(np.sqrt(np.mean(x[i:i + fr] ** 2))) > 0.015), 0)
        x = x[lead:]
        other = x if a.clean else phone(x, a.rate, a.snr, rng)
    floor = 0.002
    ws = Ws(a.host, a.port)
    log = Log()
    th = threading.Thread(target=listen, args=(ws, log), daemon=True)
    th.start()
    start = {"type": "start", "sample_rate": a.rate}
    for k, v in (("system", a.system), ("voice", a.voice), ("language", a.language), ("stt_language", a.stt_language),
                 ("silence_ms", a.silence_ms), ("early_ms", a.early_ms), ("start_ms", a.start_ms)):
        if v is not None:
            start[k] = v
    ws.send(1, json.dumps(start).encode())
    time.sleep(0.2)
    # the noise floor the server follows: half a second of the line before anyone speaks
    stream(ws, log, noise(500, a.rate, floor, rng), a.rate, rng, floor)
    results = []
    for turn in range(a.turns):
        mark = log.now()
        n_audio = len(log.audio)
        lead = noise(a.lead_ms, a.rate, floor, rng)
        tail = noise(a.tail_ms, a.rate, floor, rng)
        body = np.concatenate([lead, speech])
        t_end = stream(ws, log, body, a.rate, rng, floor)          # the last speech frame leaves here
        if a.end_message:
            ws.send(1, json.dumps({"type": "end_of_speech"}).encode())
        res = {"turn": turn, "t_last_speech_sent_ms": round((t_end - mark) * 1e3)}
        # keep the line alive with silence while the reply comes; stop after the metrics or the timeout
        sent_int = None
        t_wait = time.perf_counter()
        step = a.rate * FRAME_MS // 1000
        i = 0
        while time.perf_counter() - t_wait < 25:
            ws.send(2, pcm(tail[(i * step) % max(1, len(tail) - step):][:step] if len(tail) > step else tail))
            i += 1
            time.sleep(FRAME_MS / 1000)
            first = next((t for t, _ in log.audio[n_audio:]), None)
            if other is not None and sent_int is None and first is not None and log.now() - first >= a.interrupt_after_ms / 1e3:
                t_int = log.now()
                last_before = log.audio[-1][0] if log.audio else None
                stream(ws, log, np.concatenate([other, noise(1200, a.rate, floor, rng)]), a.rate, rng, floor)
                sent_int = t_int
                time.sleep(0.5)
                break
            if events_of(log, "metrics", mark) and other is None:
                time.sleep(0.3)
                break
        with log.lock:
            ev = [(t, e) for t, e in log.events if t >= mark]
            au = list(log.audio[n_audio:])
        t_voice_end = t_end - speech_tail_s
        res["trailing_silence_in_file_ms"] = round(speech_tail_s * 1e3)
        if au:
            res["first_byte_after_speech_end_ms"] = round((au[0][0] - t_voice_end) * 1e3)
            res["first_byte_after_last_speech_ms"] = round((au[0][0] - t_end) * 1e3)
            res["reply_audio_s"] = round(sum(len(d) for _, d in au) / 48000, 2)
        for t, e in ev:
            if e["type"] == "transcript":
                res["transcript"] = e["text"]
                res["transcript_after_last_speech_ms"] = round((t - t_end) * 1e3)
            if e["type"] == "reply_done":
                res["reply"] = e["text"]
            if e["type"] == "metrics":
                res["server"] = {k: v for k, v in e.items() if k not in ("type", "turn")}
            if e["type"] == "interrupted":
                res["interrupted"] = e
            if e["type"] == "error":
                res.setdefault("errors", []).append(e["message"])
        if sent_int is not None:
            after = [t for t, _ in au if t >= sent_int]
            res["interrupt"] = {
                "first_interrupting_frame_sent_s": round(sent_int, 3),
                "last_reply_byte_received_after_interrupt_ms": round((after[-1] - sent_int) * 1e3) if after else 0,
                "reply_bytes_after_interrupt": sum(len(d) for t, d in au if t >= sent_int),
            }
            sev = [(t, e) for t, e in ev if e["type"] == "interrupted"]
            if sev:
                res["interrupt"]["server_stop_ms"] = sev[0][1]["stop_ms"]
                res["interrupt"]["interrupted_event_after_first_frame_ms"] = round((sev[0][0] - sent_int) * 1e3)
                res["interrupt"]["last_reply_byte_before_event_ms"] = round((sev[0][0] - max([t for t, _ in au if t <= sev[0][0]] or [sev[0][0]])) * 1e3)
                nxt = [t for t, e in ev if e["type"] == "speaking_start" and t > sev[0][0]]
                stop_at = nxt[0] if nxt else float("inf")
                # audio after the event and before the answer to the interrupting speech begins
                res["interrupt"]["reply_bytes_after_event"] = sum(len(d) for t, d in au if sev[0][0] < t < stop_at)
        if a.out:
            os.makedirs(a.out, exist_ok=True)
            save_wav(os.path.join(a.out, f"reply_{turn}.wav"), b"".join(d for _, d in au))
        results.append(res)
        print(json.dumps(res), flush=True)
        if other is not None:
            break
        time.sleep(0.3)
    try:
        ws.send(8, struct.pack(">H", 1000))
    except OSError:
        pass
    if a.turns > 1 and not other:
        for key in ("first_byte_after_speech_end_ms",):
            v = sorted(r[key] for r in results if key in r)
            if v:
                print(json.dumps({"median_" + key: v[len(v) // 2], "n": len(v), "min": v[0], "max": v[-1]}))


if __name__ == "__main__":
    sys.exit(main())
