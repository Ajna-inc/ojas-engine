"""Golden data for the Mimi decoder: real codes (the codec's own encoding of a sample wave, the
first N quantisers) and the transformers `MimiModel.decode` output for them, as one safetensors file.
Usage: mimi_golden.py CODEC_DIR WAV OUT.safetensors [NUM_QUANTIZERS] [SECONDS]
The decoder runs on the host in float32."""
import sys
import numpy as np
import soundfile as sf
import torch
from safetensors.torch import save_file
from transformers import MimiModel

codec, wav, out = sys.argv[1:4]
nq = int(sys.argv[4]) if len(sys.argv) > 4 else 8
secs = float(sys.argv[5]) if len(sys.argv) > 5 else 16.0
m = MimiModel.from_pretrained(codec).eval()
x, sr = sf.read(wav, dtype="float32")
if x.ndim > 1:
    x = x.mean(1)
if sr != 24000:
    import torchaudio
    x = torchaudio.functional.resample(torch.from_numpy(x), sr, 24000).numpy()
x = x[: int(secs * 24000)]
with torch.inference_mode():
    codes = m.encode(torch.from_numpy(x)[None, None], num_quantizers=nq).audio_codes
    audio = m.decode(codes).audio_values
print("codes", tuple(codes.shape), "audio", tuple(audio.shape))
save_file({"codes": codes[0].to(torch.int32).contiguous(), "audio": audio[0, 0].contiguous()}, out)
