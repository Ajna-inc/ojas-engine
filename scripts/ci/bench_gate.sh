#!/usr/bin/env bash
# Local regression gate for the benchmark harness (no hosted CI has a GPU here).
# Usage: scripts/ci/bench_gate.sh <baseline-dir> <fresh-results-dir>
# Exit codes: 0 pass, 1 regression, 2 accuracy, 3 environment (a scheduler may retry 3 only).
set -u
here="$(cd "$(dirname "$0")/../.." && pwd)"
[ $# -eq 2 ] || { echo "usage: $0 <baseline-dir> <fresh-results-dir>" >&2; exit 3; }
out="$(python3 "$here/bench/run.py" gate --baseline "$1" --results "$2")"
code=$?
printf '%s\n' "$out"
printf '\n## bench gate\n\nexit code %d\n\n```\n%s\n```\n' "$code" "$out" > "${BENCH_GATE_SUMMARY:-/dev/null}"
exit $code
