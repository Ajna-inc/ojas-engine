"""Audio and text measures of the speech quality gate. Only numpy and scipy; no model is loaded here."""
import re
import unicodedata
import numpy as np
from scipy import signal

SR = 24000


# ---------------------------------------------------------------- text

_NUKTA = {"\u093c": ""}  # the nukta is dropped: क़ and क are one letter here
_CHAND = {"\u0901": "\u0902"}  # chandrabindu to anusvara
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def normalise(text, lang="en"):
    """Lower case, no punctuation, digits spelled out for English, nukta and chandrabindu folded for Devanagari."""
    t = unicodedata.normalize("NFC", text).lower()
    t = unicodedata.normalize("NFD", t) if lang != "en" else t
    if lang != "en":
        t = "".join(_NUKTA.get(c, _CHAND.get(c, c)) for c in t)
        t = unicodedata.normalize("NFC", t)
    t = t.replace("\u200c", "").replace("\u200d", "")
    t = t.replace("%", " percent ").replace("$", " dollars ").replace("\u20b9", " rupees ")
    if lang == "en":
        from num2words import num2words
        t = re.sub(r"(\d+)(st|nd|rd|th)\b", lambda m: num2words(int(m.group(1)), to="ordinal"), t)
        t = re.sub(r"(\d),(\d{3})", r"\1\2", t)
        t = re.sub(r"(\d+)\.(\d+)", lambda m: num2words(int(m.group(1))) + " point " + " ".join(num2words(int(d)) for d in m.group(2)), t)
        t = re.sub(r"\b0(\d)\b", r"zero \1", t)
        t = re.sub(r"\d+", lambda m: num2words(int(m.group(0))), t)
        t = t.replace("-", " ")
    t = _PUNCT.sub(" ", t)
    return " ".join(t.split())


def edit_distance(a, b):
    if not a:
        return len(b)
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def wer(ref, hyp):
    """(errors, reference words) over whitespace words of already normalised strings."""
    r, h = ref.split(), hyp.split()
    return edit_distance(r, h), len(r)


def cer(ref, hyp):
    """(errors, reference characters) with spaces removed."""
    r, h = ref.replace(" ", ""), hyp.replace(" ", "")
    return edit_distance(r, h), len(r)


def score_text(ref, hyp, lang):
    """Error rate of `hyp` against `ref`: word error for English, character error for the Indic languages."""
    a, b = normalise(ref, lang), normalise(hyp, lang)
    e, n = (wer if lang == "en" else cer)(a, b)
    return e, max(n, 1)


def has_loop(text, n=3, times=4):
    """True when some word n-gram occurs `times` or more times in a row (the decoder's looping failure)."""
    w = text.split()
    for k in range(1, 7):
        run = 1
        for i in range(k, len(w)):
            if w[i - k:i] == w[i:i + k] if i + k <= len(w) else False:
                run += 1
                if run >= times:
                    return True
            else:
                run = 1
    return False


# ---------------------------------------------------------------- audio

def to_mono(a):
    a = np.asarray(a, dtype=np.float64)
    return a.mean(axis=1) if a.ndim > 1 else a


def resample(a, sr_from, sr_to):
    if sr_from == sr_to:
        return np.asarray(a)
    from math import gcd
    g = gcd(sr_from, sr_to)
    return signal.resample_poly(a, sr_to // g, sr_from // g)


_MEL = {}


def mel_filters(sr=SR, n_fft=1024, n_mels=80, fmax=None):
    key = (sr, n_fft, n_mels, fmax)
    if key not in _MEL:
        fmax = fmax or sr / 2
        hz = lambda m: 700 * (10 ** (m / 2595) - 1)
        mel = lambda f: 2595 * np.log10(1 + f / 700)
        pts = hz(np.linspace(mel(0), mel(fmax), n_mels + 2))
        bins = np.fft.rfftfreq(n_fft, 1 / sr)
        fb = np.zeros((n_mels, len(bins)))
        for i in range(n_mels):
            lo, c, hi = pts[i], pts[i + 1], pts[i + 2]
            fb[i] = np.maximum(0, np.minimum((bins - lo) / (c - lo), (hi - bins) / (hi - c)))
        _MEL[key] = fb
    return _MEL[key]


def log_mel(a, sr=SR, n_fft=1024, hop=240, n_mels=80):
    """Natural-log mel spectrogram, frames x mels (80 mels over 0 to sr/2, a 10 ms hop at 24 kHz)."""
    a = np.pad(np.asarray(a, np.float64), (n_fft // 2, n_fft // 2), mode="reflect") if len(a) > n_fft // 2 else np.pad(a, (n_fft, n_fft))
    _, _, z = signal.stft(a, nperseg=n_fft, noverlap=n_fft - hop, boundary=None, padded=False, window="hann")
    p = np.abs(z) ** 2
    return np.log(np.maximum(mel_filters(sr, n_fft, n_mels) @ p, 1e-10)).T


def frame_db(a, win=480, hop=240):
    """Level of each 20 ms frame in dB relative to full scale."""
    n = max(1 + (len(a) - win) // hop, 0)
    if n == 0:
        return np.full(1, -120.0)
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    return 10 * np.log10(np.maximum(np.mean(a[idx] ** 2, axis=1), 1e-12))


def active_rms_db(a):
    """RMS in dB of the frames within 30 dB of the loudest: the level of the speech, not of the pauses."""
    d = frame_db(a)
    act = d > d.max() - 30
    return float(10 * np.log10(np.mean(10 ** (d[act] / 10))))


def f0_track(a, sr=SR, hop=240, fmin=70.0, fmax=400.0):
    """Fundamental frequency per 10 ms by normalised autocorrelation on 40 ms frames, 0 where unvoiced."""
    x = resample(a, sr, 8000)
    s2, win, h2 = 8000, 320, 80
    lo, hi = int(s2 / fmax), int(s2 / fmin)
    n = max(1 + (len(x) - win) // h2, 0)
    out = np.zeros(n)
    if n == 0:
        return out
    idx = np.arange(win)[None, :] + h2 * np.arange(n)[:, None]
    fr = x[idx] * np.hanning(win)
    fr = fr - fr.mean(axis=1, keepdims=True)
    spec = np.fft.rfft(fr, 1024, axis=1)
    ac = np.fft.irfft(np.abs(spec) ** 2, 1024, axis=1)[:, :hi + 2]
    e = ac[:, 0] + 1e-12
    r = ac / e[:, None]
    gate = frame_db(x, win, h2)[:n] if False else 10 * np.log10(np.maximum(np.mean(x[idx] ** 2, axis=1), 1e-12))
    quiet = gate < gate.max() - 35
    for i in range(n):
        if quiet[i]:
            continue
        seg = r[i, lo:hi + 1]
        k = int(np.argmax(seg))
        if seg[k] > 0.45 and 0 < k < len(seg) - 1:
            # parabolic refinement
            y0, y1, y2 = seg[k - 1], seg[k], seg[k + 1]
            d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-12)
            out[i] = s2 / (lo + k + d)
    return out


def f0_stats(f0):
    v = f0[f0 > 0]
    if len(v) < 5:
        return {"voiced": 0.0, "median": 0.0, "semitone_sd": 0.0}
    st = 12 * np.log2(v / np.median(v))
    return {"voiced": float(len(v) / len(f0)), "median": float(np.median(v)), "semitone_sd": float(np.std(st))}


def band_energy_db(a, sr=SR):
    """Share of energy in four bands (0-1, 1-3, 3-6, 6-12 kHz) in dB relative to the total."""
    f, p = signal.welch(a, sr, nperseg=2048)
    tot = p.sum() + 1e-20
    edges = [(0, 1000), (1000, 3000), (3000, 6000), (6000, 12000)]
    return [float(10 * np.log10(p[(f >= lo) & (f < hi)].sum() / tot + 1e-12)) for lo, hi in edges]


def spectral_flatness(a, sr=SR):
    f, p = signal.welch(a, sr, nperseg=1024)
    p = p[(f > 100) & (f < 8000)] + 1e-20
    return float(np.exp(np.mean(np.log(p))) / np.mean(p))


def click_rate(a, sr=SR):
    """Clicks per second: samples whose jump from the previous sample is 10 times the local jump level (and above
    0.04 of full scale). Speech has smooth jumps; a splice or a dropped sample does not."""
    d = np.abs(np.diff(a))
    if len(d) < 1000:
        return 0.0
    w = int(0.005 * sr)
    k = np.ones(2 * w + 1) / (2 * w + 1)
    local = np.sqrt(np.maximum(np.convolve(d ** 2, k, mode="same") - d ** 2 / (2 * w + 1), 1e-12))
    hit = (d > 10 * local) & (d > 0.04)
    # one event per 2 ms
    ev = 0
    last = -10 ** 9
    for i in np.flatnonzero(hit):
        if i - last > int(0.002 * sr):
            ev += 1
        last = i
    return ev / (len(a) / sr)


def silences(a, sr=SR, floor_db=-45.0):
    """(leading, longest internal, trailing) silence in seconds: runs of 20 ms frames more than 45 dB below
    the loudest frame, measured on frames of the signal's own level."""
    d = frame_db(a)
    quiet = d < max(d.max() + floor_db, -80.0)
    n = len(quiet)
    if quiet.all():
        return n * 0.01, 0.0, 0.0
    first = int(np.argmax(~quiet))
    last = n - 1 - int(np.argmax(~quiet[::-1]))
    longest = run = 0
    for q in quiet[first:last + 1]:
        run = run + 1 if q else 0
        longest = max(longest, run)
    return first * 0.01, longest * 0.01, (n - 1 - last) * 0.01


def repeated_segment(a, sr=SR, win_s=1.5, hop_s=0.25, thresh=0.985):
    """Highest cosine similarity between the log-mel patterns of two windows of 1.5 s that do not overlap.
    Natural speech stays under about 0.97; a looped phrase is close to 1."""
    m = log_mel(a, sr, hop=480)  # 20 ms frames
    wf, hf = int(win_s / 0.02), int(hop_s / 0.02)
    if len(m) < 2 * wf + hf:
        return 0.0
    m = m - m.mean(axis=0, keepdims=True) * 0  # keep absolute levels
    pats = np.array([m[i:i + wf].ravel() for i in range(0, len(m) - wf + 1, hf)])
    act = np.array([frame_db(a[i * 480:(i + wf) * 480]).max() for i in range(0, len(m) - wf + 1, hf)])
    pats = pats - pats.mean(axis=1, keepdims=True)
    nrm = np.linalg.norm(pats, axis=1) + 1e-9
    sim = (pats @ pats.T) / (nrm[:, None] * nrm[None, :])
    best = 0.0
    step = wf // hf
    for i in range(len(pats)):
        for j in range(i + step, len(pats)):
            if act[i] > -50 and act[j] > -50 and sim[i, j] > best:
                best = sim[i, j]
    return float(best)


def dtw_mel(x, y):
    """Distance of two log-mel spectrograms (frames x mels) along the best alignment, steps (1,1) (1,2) (2,1):
    the mean over the path of the root-mean-square difference of the log spectra, in natural-log units."""
    n, m = len(x), len(y)
    if n < 3 or m < 3:
        return float("nan")
    d2 = (x ** 2).sum(1)[:, None] + (y ** 2).sum(1)[None, :] - 2 * x @ y.T
    c = np.sqrt(np.maximum(d2, 0) / x.shape[1])
    inf = 1e9
    D = np.full((n, m), inf)
    D[0, 0] = c[0, 0]
    for i in range(1, n):
        best = np.full(m, inf)
        best[1:] = D[i - 1][:-1]
        best[2:] = np.minimum(best[2:], D[i - 1][:-2])
        if i >= 2:
            best[1:] = np.minimum(best[1:], D[i - 2][:-1])
        D[i] = best + c[i]
    if D[-1, -1] >= inf / 2:
        # the steps allow a length ratio of at most two: for clips further apart there is no alignment, and the duration
        # and bad-clip metrics already count them
        return float("nan")
    return float(D[-1, -1] / (n + m))


def aligned_mel_distance(a, b):
    """Spectral distance of two utterances of the same text, tolerant of timing (40 ms frames)."""
    return dtw_mel(log_mel(a, hop=960), log_mel(b, hop=960)) * 2


def frame_mel_distance(a, b):
    """Mean absolute log-mel difference over frames when the two clips have the same length (within 5 %)."""
    x, y = log_mel(a), log_mel(b)
    n = min(len(x), len(y))
    return float(np.abs(x[:n] - y[:n]).mean())


def f0_correlation(a, b):
    fa, fb = f0_track(a), f0_track(b)
    n = min(len(fa), len(fb))
    fa, fb = fa[:n], fb[:n]
    both = (fa > 0) & (fb > 0)
    if both.sum() < 20:
        return float("nan")
    return float(np.corrcoef(np.log(fa[both]), np.log(fb[both]))[0, 1])


def clip_metrics(a, sr=SR):
    """Absolute properties of one clip."""
    a = np.asarray(a, np.float64)
    if len(a) < sr // 20:
        return {"dur": len(a) / sr, "empty": True}
    sil = silences(a, sr)
    f = f0_stats(f0_track(a, sr))
    return {
        "dur": len(a) / sr, "empty": False,
        "peak": float(np.abs(a).max()), "clip_frac": float(np.mean(np.abs(a) >= 0.999)),
        "dc": float(abs(a.mean())), "rms_db": active_rms_db(a),
        "clicks_per_s": click_rate(a, sr), "lead_s": sil[0], "gap_s": sil[1], "tail_s": sil[2],
        "repeat_sim": repeated_segment(a, sr), "flatness": spectral_flatness(a, sr),
        "bands_db": band_energy_db(a, sr), "f0_voiced": f["voiced"], "f0_median": f["median"], "f0_sd_st": f["semitone_sd"],
    }
