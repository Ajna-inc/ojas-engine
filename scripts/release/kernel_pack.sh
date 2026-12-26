#!/usr/bin/env bash
# Compile the CUDA kernels of this checkout into a kernel pack: machine code per GPU architecture that
# `ojas` loads instead of compiling at run time.
#
#   scripts/release/kernel_pack.sh <out-dir> [archs]
#
# `archs` is a comma-separated list (default sm_86,sm_89). Needs a CUDA toolkit's NVRTC library and
# headers on the machine that builds the pack (CUDA_PATH, and its lib64 on LD_LIBRARY_PATH); the machines that
# use the pack need neither. A pack holds only kernels of this exact source: build it from the
# same checkout as the binary.
set -euo pipefail
out=${1:?usage: kernel_pack.sh <out-dir> [archs]}
archs=${2:-sm_86,sm_89}
here=$(cd "$(dirname "$0")/../.." && pwd)
cd "$here"
cargo run --release --locked -p ojas-cuda --example kernel_pack -- "$out" --arch "$archs"
