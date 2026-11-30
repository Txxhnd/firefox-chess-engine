#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "[1/2] Compiling Rust chess engine to WebAssembly (wasm32-unknown-unknown + SIMD128)..."
RUSTFLAGS="-C target-feature=+simd128" cargo build --manifest-path engine/Cargo.toml --target wasm32-unknown-unknown --release

echo "[2/2] Copying chess_engine.wasm into extension/wasm/..."
mkdir -p extension/wasm
cp engine/target/wasm32-unknown-unknown/release/chess_engine_wasm.wasm extension/wasm/chess_engine.wasm

ls -lh extension/wasm/chess_engine.wasm
echo "Done! Load extension/manifest.json in Firefox via about:debugging."
