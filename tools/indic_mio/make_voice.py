"""Encode a reference clip into a global embedding (128 floats) with the reference codec + WavLM."""
import sys, torch, soundfile as sf, torchaudio
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import ref_codec
wav, sr = sf.read(sys.argv[1], dtype="float32")
if wav.ndim > 1: wav = wav.mean(1)
w = torchaudio.functional.resample(torch.from_numpy(wav), sr, 24000)
m, _ = ref_codec.load()
with torch.inference_mode():
    f = m.encode(w)
torch.save(f.global_embedding.cpu(), sys.argv[2]); print(f.global_embedding.shape, f.content_token_indices.shape)
