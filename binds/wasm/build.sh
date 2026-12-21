#!/bin/sh
# Builds both WebAssembly packages (run from anywhere):
#   pkg/          single-threaded CPU + WebGPU, runs on any page;
#   pkg-threads/  CPU on Web Workers (rayon) + WebGPU, needs a cross-origin-isolated page
#                 (COOP: same-origin, COEP: require-corp; `serve.py` sets both).
# Needs wasm-pack and, for pkg-threads, the nightly `rust-src` component (std is rebuilt with atomics).
set -e
cd "$(dirname "$0")"
wasm-pack build --release --target web --out-dir pkg
RUSTFLAGS='-C target-feature=+atomics,+bulk-memory,+mutable-globals' \
  wasm-pack build --release --target web --out-dir pkg-threads -- --features threads -Z build-std=panic_abort,std
echo "built pkg/ and pkg-threads/; serve with: python3 serve.py"
