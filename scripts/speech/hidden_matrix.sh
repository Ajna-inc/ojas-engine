#!/usr/bin/env bash
# Runs one speech model three ways and compares the results byte for byte (audio) or token for token (text):
#   compiled   the original model files, kernels compiled at run time, the toolkit visible
#   vendor     packs and kernel pack, the toolkit hidden, the vendor driver
#   own        packs and kernel pack, the toolkit and the vendor library hidden, Ojas's own driver
#
#   scripts/speech/hidden_matrix.sh <case> <out-dir> [vendor|own|compiled ...]
#
# Cases: kokoro whisper-turbo tara veena svara svara-cal rumik indic-mio. Environment: OJAS (the binary), GATE (whisper_gate),
# KPACK (kernel pack dir), PACKS (pack dir), MODELS (the models root), KOKORO_DIR, CLIP (a 16 kHz f32 clip), SVARA_CAL (a calibrated
# pack) and SVARA_CAL_SRC (the calibrated safetensors file it was made from, used by the compiled way).
# The card lock is taken here: shared for the first two ways, exclusive for the own driver (which should run on a quiet card).
set -uo pipefail
case_=${1:?case}; out=${2:?out dir}; shift 2
ways=("$@"); [ ${#ways[@]} -gt 0 ] || ways=(compiled vendor own)
here=$(cd "$(dirname "$0")" && pwd)
: "${OJAS:?}" "${GATE:?}" "${KPACK:?}" "${PACKS:?}" "${MODELS:?}" "${CLIP:?}"
mkdir -p "$out"
text="Hello there, this is a short test."
hindi="नमस्ते, आज आपका दिन कैसा रहा?"
cmd=() ; stt=0
case $case_ in
  kokoro)      cmd=("$OJAS" tts "${KOKORO_DIR:?}" "$text" --tts-device cuda) ;;
  whisper-turbo) stt=1; model="$MODELS/stt/whisper-large-v3-turbo-f32.gguf"; packed="$PACKS/whisper-large-v3-turbo-int8.gguf" ;;
  tara)        stt=1; model="$MODELS/stt/hindi/tara-f32.gguf"; packed="$PACKS/tara-int8.gguf" ;;
  veena)       cmd=("$OJAS" tts-llm "$MODELS/tts/veena" "$hindi" --tts-quant int4 --tts-max-tokens 400) ;;
  svara)       cmd=("$OJAS" tts-llm "$MODELS/tts/svara-tts-v1" "$hindi" --voice "Hindi (Female)" --tts-quant int4e --tts-max-tokens 400) ;;
  svara-cal)   cmd=("$OJAS" tts-llm "$MODELS/tts/svara-tts-v1" "$hindi" --voice "Hindi (Female)" --tts-quant int4 --tts-weights @CAL@ --tts-max-tokens 400) ;;
  rumik)       cmd=("$OJAS" tts-llm "$MODELS/tts/indic-candidates/rumik-oss-1" "$hindi" --voice ira --tts-max-tokens 300) ;;
  indic-mio)   cmd=("$OJAS" tts-llm "$MODELS/tts/indic-candidates/indic-mio" "$hindi" --tts-max-tokens 300) ;;
  *) echo "unknown case $case_" >&2; exit 2 ;;
esac
digest() { # file -> sha256 of the audio, or of the token lines of a transcript
  if [ $stt = 1 ]; then python3 -I -c '
import json,sys,hashlib
t=[json.loads(l)["tokens"] for l in open(sys.argv[1]) if l.startswith("{") and "tokens" in l]
print(hashlib.sha256(json.dumps(t).encode()).hexdigest()[:16], sum(map(len,t)),"tokens")' "$1"; else sha256sum "$1" | cut -c1-16; fi
}
for way in "${ways[@]}"; do
  f="$out/$case_.$way"; env=(); wrap=(); lock=(flock -s /tmp/ojas-gpu.lock)
  case $way in
    compiled) env=(OJAS_PACK=0) ;;
    vendor)   env=(OJAS_KERNEL_PACK="$KPACK" OJAS_PACK_DIR="$PACKS"); wrap=("$here/hidden.sh") ;;
    own)      env=(OJAS_KERNEL_PACK="$KPACK" OJAS_PACK_DIR="$PACKS" OJAS_CUDA_DRIVER=own); wrap=("$here/hidden.sh" --no-libcuda); lock=(flock /tmp/ojas-gpu.lock) ;;
  esac
  if [ $stt = 1 ]; then
    m=$model; [ $way = compiled ] || m=$packed
    run=("${wrap[@]}" "$GATE" "$m" "$CLIP" --lang hi --runs 1)
  else
    cal=${SVARA_CAL:-}; [ $way = compiled ] && cal=${SVARA_CAL_SRC:-$cal}   # compiled: the safetensors file, otherwise its pack
    run=("${wrap[@]}" "${cmd[@]/@CAL@/$cal}" --out "$f.wav")
  fi
  s=$(date +%s.%N)
  "${lock[@]}" env "${env[@]}" timeout 110 "${run[@]}" > "$f.out" 2> "$f.err"; rc=$?
  e=$(date +%s.%N)
  [ $stt = 1 ] && d=$(digest "$f.out") || d=$(digest "$f.wav" 2>/dev/null || echo none)
  printf "%-14s %-9s exit %s  %5.1f s  %s\n" "$case_" "$way" "$rc" "$(echo "$e - $s" | bc)" "$d"
done
