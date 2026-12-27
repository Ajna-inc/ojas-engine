"""Reference MioCodec decode (host PyTorch) used for goldens and as the fidelity reference."""
import sys, numpy as np, torch
SRC = "/media/vinay/Seagate Bac/ojas-models/tts/scratch-mio/MioCodec/src"
CODEC = "/media/vinay/Seagate Bac/ojas-models/tts/codecs/miocodec-25hz-24khz"

def load(device="cpu"):
    sys.path.insert(0, SRC)
    from miocodec import MioCodecModel
    from safetensors.torch import load_file
    m = MioCodecModel.from_hparams(CODEC + "/config.yaml")
    sd = load_file(CODEC + "/model.safetensors")
    missing = m.load_state_dict(sd, strict=False)
    return m.eval().to(device), missing

if __name__ == "__main__":
    m, miss = load()
    print("missing", [k for k in miss.missing_keys][:10], len(miss.missing_keys), "unexpected", miss.unexpected_keys[:5])
