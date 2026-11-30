#!/usr/bin/env bash
# build_variant.sh <net.bin> <out_dir>
# Builds the engine with a different embedded NNUE (any hidden size) in <out_dir>, leaving the main
# crate untouched. Prints the paths of the `uci`, `bench` and `evalfit` binaries for that net, e.g.
#   selfplay data/openings.txt 200 60000 4 - 40 uci:<out_dir>/target/release/uci 40
set -euo pipefail
net=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
out=$2
here=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$out"
[ "$(cd "$out" && pwd)" != "$here" ] || { echo "out_dir must not be the engine folder" >&2; exit 1; }
cp "$here/Cargo.toml" "$here/Cargo.lock" "$out/"
rm -rf "$out/src" && cp -R "$here/src" "$out/src"   # fresh copy; the net is replaced below
cp "$net" "$out/src/nnue_weights.bin"
cargo build --quiet --release --manifest-path "$out/Cargo.toml" --bin uci --bin bench --bin evalfit
echo "$out/target/release/uci"
echo "$out/target/release/bench"
echo "$out/target/release/evalfit"
