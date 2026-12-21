#!/bin/sh
# Builds both WebAssembly packages (run from anywhere):
#   pkg/          single-threaded CPU + WebGPU, runs on any page;
#   pkg-threads/  CPU on Web Workers (rayon) + WebGPU, needs a cross-origin-isolated page
#                 (COOP: same-origin, COEP: require-corp; `serve.py` sets both).
# Needs wasm-pack and, for pkg-threads, the nightly `rust-src` component (std is rebuilt with atomics).
set -e
cd "$(dirname "$0")"
wasm-pack build --release --target web --out-dir pkg
# Shared memory must be requested from the linker explicitly: `+atomics` alone left the memory
# unshared (a "DataCloneError: WebAssembly.Memory object could not be cloned" when the workers
# start). Flags as in wasm-bindgen-rayon's setup; max memory 4 GiB (the wasm32 limit).
THREAD_FLAGS='-C target-feature=+atomics,+bulk-memory,+mutable-globals'
for a in --shared-memory --max-memory=4294967296 --import-memory --export=__wasm_init_tls --export=__tls_size --export=__tls_align --export=__tls_base; do
  THREAD_FLAGS="$THREAD_FLAGS -C link-arg=$a"
done
RUSTFLAGS="$THREAD_FLAGS" \
  wasm-pack build --release --target web --out-dir pkg-threads -- --features threads -Z build-std=panic_abort,std
# wasm-bindgen-rayon's workers import the package as `../../..`, the *directory* pkg-threads/,
# which only a bundler resolves (to the package's entry); a static server returns a listing and
# the thread pool never starts. Point it at the entry file, so pkg-threads/ works unbundled.
sed -i.bak "s|import('../../..')|import('../../../lee_filter.js')|" pkg-threads/snippets/wasm-bindgen-rayon-*/src/workerHelpers.js
rm -f pkg-threads/snippets/wasm-bindgen-rayon-*/src/workerHelpers.js.bak
grep -q "import('../../../lee_filter.js')" pkg-threads/snippets/wasm-bindgen-rayon-*/src/workerHelpers.js
echo "built pkg/ and pkg-threads/; serve with: python3 serve.py"
