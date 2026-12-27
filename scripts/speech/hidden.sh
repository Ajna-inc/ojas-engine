#!/usr/bin/env bash
# Runs a command in a private mount namespace where the CUDA toolkit (and so libnvrtc) is gone and,
# with --no-libcuda, the vendor driver's library too: what a machine without the toolkit looks like.
#
#   scripts/speech/hidden.sh [--no-libcuda] <command> [args...]
#
# Nothing on the machine changes; the mounts live and die with the command. OJAS_NVRTC=0 and
# OJAS_KERNEL_CACHE=0 are set, so a kernel that is not in the pack is an error instead of a compile.
set -euo pipefail
hide_cuda=0
[ "${1:-}" = "--no-libcuda" ] && { hide_cuda=1; shift; }
[ $# -gt 0 ] || { echo "usage: hidden.sh [--no-libcuda] <command> [args...]" >&2; exit 2; }
export HIDE_LIBCUDA=$hide_cuda
exec unshare -rm bash -c '
  set -e
  for d in /usr/local/cuda* /opt/cuda*; do
    [ -d "$d" ] && [ ! -L "$d" ] && mount -t tmpfs none "$d"
  done
  if [ "$HIDE_LIBCUDA" = 1 ]; then
    for f in /lib/x86_64-linux-gnu/libcuda.so* /usr/lib/x86_64-linux-gnu/libcuda.so* /lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so* /lib/x86_64-linux-gnu/libnvidia-nvvm.so*; do
      [ -e "$f" ] && [ ! -L "$f" ] && mount --bind /dev/null "$f"
    done
  fi
  unset CUDA_PATH LD_LIBRARY_PATH
  export OJAS_NVRTC=0 OJAS_KERNEL_CACHE=0
  exec "$@"
' hidden "$@"
