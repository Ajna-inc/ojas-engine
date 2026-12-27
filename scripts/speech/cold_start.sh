#!/usr/bin/env bash
# Process start to first result for the speech models, with the page cache emptied first ("cold") and with the
# files read before ("warm"), from the original model files and from their packs, with the toolkit hidden.
#
#   scripts/speech/cold_start.sh <ojas> <whisper_gate> <kernel-pack-dir> <pack-dir> <models-root>
#
# <models-root> holds tts/{veena,snac_24khz}, stt/ and a Kokoro directory is given by $KOKORO_DIR. The card should
# be quiet: the script says nothing about what else runs on it.
set -uo pipefail
ojas=$1; gate=$2; kpack=$3; packs=$4; root=$5
kokoro=${KOKORO_DIR:?KOKORO_DIR}
here=$(cd "$(dirname "$0")" && pwd)
clip=${CLIP:?CLIP is a 16 kHz f32 clip}
evict() { python3 -I -c '
import os,sys
for p in sys.argv[1:]:
    fs=[os.path.join(r,f) for r,_,fl in os.walk(p) for f in fl] if os.path.isdir(p) else [p]
    for f in fs:
        try:
            fd=os.open(f,os.O_RDONLY); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED); os.close(fd)
        except OSError: pass' "$@"; }
# Seconds for one command, counted from the moment the card and the disk are this script's (the locks are taken first,
# so another job's wait is not in the time); the exit status is added when it is not 0.
secs() {
  flock /tmp/ojas-gpu.lock flock /tmp/ojas-hdd.lock bash -c 'a=$(date +%s.%N); "$@" > /dev/null 2>&1; rc=$?; b=$(date +%s.%N)
    printf "%.2f s%s" "$(echo "$b - $a" | bc)" "$([ $rc = 0 ] || echo " (exit $rc)")"' _ "$@"
}
export OJAS_KERNEL_PACK=$kpack
run() { "$here/hidden.sh" "$@"; }
text="Hello there, this is a short test."
echo "model | files | cold | warm"
# Kokoro: original (OJAS_PACK=0) and pack
for mode in original pack; do
  export OJAS_PACK_DIR=$packs; [ $mode = original ] && export OJAS_PACK=0 || unset OJAS_PACK
  evict "$kokoro" "$kpack" "$packs/kokoro.ojpk"
  cold=$(secs "$here/hidden.sh" "$ojas" tts "$kokoro" "$text" --tts-device cuda --out /dev/null)
  warm=$(secs "$here/hidden.sh" "$ojas" tts "$kokoro" "$text" --tts-device cuda --out /dev/null)
  echo "Kokoro | $mode | $cold | $warm"
done
unset OJAS_PACK
# Whisper turbo
w="$root/stt/whisper-large-v3-turbo-f32.gguf"; wp="$packs/whisper-large-v3-turbo-int8.gguf"
for f in "$w" "$wp"; do
  evict "$f" "$kpack"
  cold=$(secs "$here/hidden.sh" "$gate" "$f" "$clip" --runs 1)
  warm=$(secs "$here/hidden.sh" "$gate" "$f" "$clip" --runs 1)
  echo "Whisper turbo | $(basename "$f") | $cold | $warm"
done
# Veena, original and pack
v="$root/tts/veena"
for mode in original pack; do
  export OJAS_PACK_DIR=$packs; [ $mode = original ] && export OJAS_PACK=0
  evict "$v" "$root/tts/snac_24khz" "$kpack" "$packs/veena.int4.ojpk" "$packs/snac_24khz.ojpk"
  cold=$(secs "$here/hidden.sh" "$ojas" tts-llm "$v" "$text" --tts-quant int4 --out /dev/null)
  warm=$(secs "$here/hidden.sh" "$ojas" tts-llm "$v" "$text" --tts-quant int4 --out /dev/null)
  echo "Veena int4 | $mode | $cold | $warm"
  unset OJAS_PACK
done
