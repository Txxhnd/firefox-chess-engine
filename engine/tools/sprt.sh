#!/usr/bin/env bash
# sprt.sh <base-git-ref> [nodes=60000] [elo0=0] [elo1=10] [concurrency=all cores]
#
# SPRT test of the working tree (candidate, "dev") against an earlier commit (baseline, "base"):
#   engine/tools/sprt.sh HEAD          # is my uncommitted change an improvement?
#   engine/tools/sprt.sh v9-tag 60000 0 5
#
# Both sides are built from source (`uci` binary) and play with a fixed node budget per move,
# so results do not depend on machine load. Openings: Stockfish's CC0 8moves_v3 book (downloaded once).
# The test stops as soon as the result is statistically clear:
#   H1 accepted = candidate is at least elo1 better (keep it); H0 accepted = not better than elo0 (drop it).
# Needs fastchess (https://github.com/Disservin/fastchess) on PATH or in ~/.local/bin.
set -euo pipefail

base_ref=${1:?usage: sprt.sh <base-git-ref> [nodes] [elo0] [elo1] [concurrency]}
nodes=${2:-60000}
elo0=${3:-0}
elo1=${4:-10}
conc=${5:-$(sysctl -n hw.ncpu 2>/dev/null || nproc)}

engine=$(cd "$(dirname "$0")/.." && pwd)
root=$(git -C "$engine" rev-parse --show-toplevel)
work=${SPRT_DIR:-${TMPDIR:-/tmp}/sprt}
book=${SPRT_BOOK:-$HOME/.cache/chess-books/8moves_v3.pgn}
fastchess=${FASTCHESS:-$(command -v fastchess || echo "$HOME/.local/bin/fastchess")}
[ -x "$fastchess" ] || { echo "fastchess not found (set FASTCHESS=/path/to/fastchess)" >&2; exit 1; }

if [ ! -f "$book" ]; then
    mkdir -p "$(dirname "$book")"
    curl -sfL https://github.com/official-stockfish/books/raw/master/8moves_v3.pgn.zip -o "$book.zip"
    unzip -o -q "$book.zip" -d "$(dirname "$book")"
fi

base_sha=$(git -C "$root" rev-parse --short "$base_ref")
mkdir -p "$work"
rm -rf "$work/base_src" && mkdir -p "$work/base_src"
git -C "$root" archive "$base_ref" engine | tar -x -C "$work/base_src"
echo "building base ($base_ref = $base_sha) and dev (working tree)..."
cargo build -q --release --bin uci --manifest-path "$work/base_src/engine/Cargo.toml"
cargo build -q --release --bin uci --manifest-path "$engine/Cargo.toml"
# copies, so rebuilding the working tree during a test cannot change the candidate mid-run
cp "$work/base_src/engine/target/release/uci" "$work/base_uci"
cp "$engine/target/release/uci" "$work/dev_uci"

stamp=$(date +%Y%m%d-%H%M%S)
echo "SPRT dev vs base $base_sha | nodes=$nodes elo0=$elo0 elo1=$elo1 | concurrency $conc | log: $work/sprt-$stamp.log"
cd "$work"   # fastchess writes config.json (its resume state) into the current folder
"$fastchess" \
    -engine cmd="$work/dev_uci" name=dev \
    -engine cmd="$work/base_uci" name="base-$base_sha" \
    -each proto=uci tc=inf nodes="$nodes" option.Level=6 option.OwnBook=false option.Hash=8 \
    -openings file="$book" format=pgn order=random \
    -rounds 20000 -games 2 -repeat -concurrency "$conc" \
    -sprt elo0="$elo0" elo1="$elo1" alpha=0.05 beta=0.05 \
    -resign movecount=3 score=1000 -draw movenumber=40 movecount=8 score=10 \
    -ratinginterval 20 -pgnout file="$work/sprt-$stamp.pgn" \
    2>&1 | tee "$work/sprt-$stamp.log"
