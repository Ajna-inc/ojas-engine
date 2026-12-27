#!/usr/bin/env bash
# The speech quality gate. See tools/speech_quality/speech_quality.py or docs/SPEECH_QUALITY.md.
#   tools/speech_quality.sh [--quick] [--model kokoro|veena|svara|whisper|all] [--driver vendor|own] [--qualify] [--setting MODEL:NAME]
# Exits 1 when a metric is worse than its limit; prints a table; writes a JSON result (--json FILE).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
py="${OJAS_SPEECH_PY:-$HOME/ajna-cs/tts-venv/bin/python}"
export HF_HOME="${HF_HOME:-/media/vinay/Seagate Bac/ojas-models/tts/.hf-cache}"
exec "$py" -I -X utf8 "$here/speech_quality/speech_quality.py" "$@"
