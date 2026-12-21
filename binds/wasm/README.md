# `lee_filter` for WebAssembly

The refined Lee InSAR phase filter (Lee et al., 2020, with this project's defaults) compiled to
WebAssembly. It is a separate crate: `lib` is unchanged and target-agnostic, and this crate only
adds the JavaScript bindings. It is a workspace member but not a default member, so
`cargo build` at the root does not build it.

| Device | What runs | Precision |
|---|---|---|
| `"gpu"` | the native WGSL kernels on **WebGPU** (the same shaders as Metal / Vulkan / DX12) | $f_{32}$ |
| `"cpu"` | the CPU filter: 1 thread in `pkg/`, rayon on Web Workers in `pkg-threads/` | $f_{64}$; equal to native up to the last-bit rounding of `sin` / `cos` / `atan2` (wasm uses Rust's `libm`, not the system one) |

If `"gpu"` is requested but WebGPU is unavailable, the filter runs on the CPU and logs a console
warning, as the Python binding does.

## Build

```sh
cargo install wasm-pack                 # once
rustup component add rust-src           # once, only for pkg-threads (std rebuilt with atomics)
./build.sh                              # -> pkg/ and pkg-threads/
python3 serve.py                        # http://localhost:8000/www/
```

- **`pkg/`** runs on any page.
- **`pkg-threads/`** needs `SharedArrayBuffer`, so the page must be *cross-origin isolated*: serve
  it with `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`
  (`serve.py` does).
- The demo (`www/index.html`) picks `pkg-threads/` when `crossOriginIsolated` is true.

WebGPU is available in Chrome / Edge 113+, Safari 26+ and Firefox 141+ (Windows, macOS).

## API

```js
import init, { initGpu, initThreadPool, hasThreads, lee2020Filter, FilterOptions } from "./pkg/lee_filter.js";

await init();
if (hasThreads()) await initThreadPool(navigator.hardwareConcurrency);   // pkg-threads only
const gpu = await initGpu();            // true if WebGPU works

const o = new FilterOptions();          // library defaults
o.looks = 4;                            // number of looks L (noise model)
o.device = gpu ? "gpu" : "cpu";
// o.size = 11; o.model = "lee"; o.width = 3.0; o.revise = 0; o.variant = "anchor";
// o.coherence = Float32Array of rows * cols |rho| values (else the local estimate is used)

const r = await lee2020Filter(z, rows, cols, o);   // z: Float32Array, interleaved (re, im)
r.rows, r.cols;                         // (rows - 2e) x (cols - 2e) centres, e = floor(N / 2)
r.phase;                                // Float32Array, filtered phase in (-pi, pi]
r.b, r.rho, r.count, r.width;           // MMSE weight, coherence used, pixels in range, strip width (0: Omega)
r.device;                               // "gpu" or "cpu": what actually ran
```

`FilterOptions` fields and defaults:

| field | default | values |
|---|---|---|
| `device` | `"gpu"` | `"gpu"`, `"cpu"` |
| `looks` | 1 | $L > 0$ |
| `model` / `size` | `"vieira"` / 9 | vieira 9 or 11, lee 11 |
| `width` | `undefined` (adaptive) | one of `supportedWidths()` (vieira only) |
| `revise` | 3 | 0 (none), 3, 5, 7, 9, 11 ($\le$ size) |
| `variant` | `"complex"` | `"complex"`, `"anchor"`, `"literal"`, `"centre"` |
| `centre` | `"revised"` | `"revised"`, `"observed"` |
| `coherence` | none | `Float32Array` of $R \cdot C$ values |

## Tests

```sh
wasm-pack test --headless --chrome      # or --firefox
```

- `cpu_equals_the_library`: the binding's CPU result is bit-identical to calling `lib` directly
  (adaptive and fixed width), and bad arguments throw.
- `gpu_matches_cpu`: WebGPU against the CPU with the tolerance of the native GPU tests (phase
  within $10^{-3}$ rad except at $\le 0.5\,\%$ near-tie centres). It is skipped when the headless
  browser has no WebGPU.

Headless browsers usually expose **no** WebGPU adapter (headless Firefox does not), so there the
GPU test only logs that it was skipped. Deno implements WebGPU (Metal / Vulkan / DX12 underneath)
and loads the same `pkg/`, so it checks the WebGPU path and times it outside a browser:

```sh
deno run --allow-read deno_check.js 2048    # WebGPU vs wasm CPU: share of centres > 1e-3 rad, times
```
