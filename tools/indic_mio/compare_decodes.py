"""Level, band energy and spectral distance of decoded waves against a reference decode of the same codes.

    compare_decodes.py REF_DIR DIR... [-v]

Every directory holds `<name>.wav` for the same names. Prints, per directory, the relative L2 error of the waveform, the level
difference (dB), the four band energy differences (dB) and the repeat score, as means over the clips with the largest value of each.
The reference is made with `ref_decode.py` (the codec package, statistics of the whole utterance); the others with the engine
(`ojas-cuda` example `mio_decode`). A waveform error is only meaningful when the statistics are the same: two decodes
with different statistics differ in phase, so compare levels and bands then.
"""
import glob
import os
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "speech_quality"))
import metrics as M  # noqa: E402


def compare(ref, dirs, verbose):
    names = sorted(os.path.basename(f)[:-4] for f in glob.glob(ref + "/*.wav"))
    for d in dirs:
        rows = []
        for n in names:
            a = sf.read(f"{ref}/{n}.wav", dtype="float64")[0]
            b = sf.read(f"{d}/{n}.wav", dtype="float64")[0]
            L = min(len(a), len(b))
            a, b = a[:L], b[:L]
            ma, mb = M.clip_metrics(a), M.clip_metrics(b)
            rows.append((n, np.linalg.norm(a - b) / np.linalg.norm(a), mb["rms_db"] - ma["rms_db"], np.array(mb["bands_db"]) - np.array(ma["bands_db"]), mb["repeat_sim"], ma["repeat_sim"]))
        lv = [r[2] for r in rows]
        bands = np.array([r[3] for r in rows])
        print(f"{d}: rel L2 mean {np.mean([r[1] for r in rows]):.2e}; level {np.mean(lv):+.2f} dB (clips {min(lv):+.2f}..{max(lv):+.2f}); "
              f"bands mean {np.round(bands.mean(0), 2)} worst {np.round(np.abs(bands).max(0), 2)}; repeat max {max(r[4] for r in rows):.3f} (reference {max(r[5] for r in rows):.3f})")
        if verbose:
            for r in rows:
                print(f"   {r[0]}: rel {r[1]:.2e} level {r[2]:+.2f} bands {np.round(r[3], 2)} repeat {r[4]:.3f}/{r[5]:.3f}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "-v"]
    compare(args[0], args[1:], "-v" in sys.argv)
