#!/usr/bin/env bash
# Pack a built `ojas` into a release archive.
#
#   scripts/release/package.sh <name> <binary> [--kernels DIR] [--zip] [--out DIR]
#
# Makes <out>/<name>.tar.gz (or .zip with --zip) holding one folder, <name>/, with the binary,
# `kernels/` (a kernel pack, when given), README.md and LICENSE. `ojas` finds `kernels/` beside itself.
# <out> defaults to dist/. Prints the archive's path.
set -euo pipefail
name=${1:?usage: package.sh <name> <binary> [--kernels DIR] [--zip] [--out DIR]}
binary=${2:?usage: package.sh <name> <binary> [--kernels DIR] [--zip] [--out DIR]}
shift 2
kernels=""; zip=0; out=dist
while [ $# -gt 0 ]; do
    case $1 in
        --kernels) kernels=${2:?--kernels needs a folder}; shift 2 ;;
        --zip) zip=1; shift ;;
        --out) out=${2:?--out needs a folder}; shift 2 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
here=$(cd "$(dirname "$0")/../.." && pwd)
[ -f "$binary" ] || { echo "no binary at $binary" >&2; exit 1; }
[ -z "$kernels" ] || [ -d "$kernels" ] || { echo "no kernel pack at $kernels" >&2; exit 1; }

mkdir -p "$out"
out=$(cd "$out" && pwd)
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
mkdir "$stage/$name"
cp "$binary" "$stage/$name/"
chmod +x "$stage/$name/$(basename "$binary")"
cp "$here/README.md" "$here/LICENSE" "$stage/$name/"
if [ -n "$kernels" ]; then
    mkdir "$stage/$name/kernels"
    cp "$kernels"/* "$stage/$name/kernels/"
fi
if [ "$zip" = 1 ]; then
    (cd "$stage" && zip -qr "$out/$name.zip" "$name")
    echo "$out/$name.zip"
else
    tar -C "$stage" -czf "$out/$name.tar.gz" "$name"
    echo "$out/$name.tar.gz"
fi
