# Cost of the extra precision on each architecture

This report covers two additions: a finer noise lookup table, and double-$f_{32}$ ("df64") arithmetic on the GPU. For each architecture this machine can reach, it measures what they cost and how much accuracy they buy. The design is described in the `gpu` module docs (section *Precision*) and the `noise::table` docs. The history is in `optimizations.md` §28–29.

All runs used an Apple M3 Pro (11 CPU cores) on macOS 15. Every image was filtered with vieira 9×9, adaptive strip width, $L = 4$ and the library defaults. Times are end to end (upload, every pass, readback), best of 5. Accuracy is $\vert\Delta\hat\psi\vert$ against the $f_{64}$ CPU filter on the same input.

![time against median error](docs/precision/cost_vs_error.png)

## GPU precision modes

| mode | what is computed as df64 |
|---|---|
| `f32` | nothing (the previous kernels, unchanged) |
| `df64-sums` | the input, the phasors, every sum, every comparison and the result; the per-point angles stay $f_{32}$ |
| `df64` (**default**) | everything, including the per-point angles, the fringe rate, the IDW weights and the table index |

You choose the mode per context (`Gpu::set_precision`) or per call (`*_with_precision`; Python `precision=`; WASM `FilterOptions.precision`). Each device runs a self-test before its first df64 call. If the test fails, the default falls back to `f32` with a warning, and an explicit `df64` request is an error.

## Native GPU: Metal (wgpu 30)

Self-test: passed, TwoProd uses `fma`. Data: `docs/precision/native_metal.json` (`cargo run --release -p app --example precision_bench`).

| size | precision | phase only | all outputs | slowdown vs f32 | median $\vert\Delta\hat\psi\vert$ | p99 | max | off by $\gt 10^{-3}$ |
|---|---|---|---|---|---|---|---|---|
| 512² | CPU, rayon ($f_{64}$) | 22.1 ms | | | reference | | | |
| | f32 | 5.8 ms | 6.1 ms | 1× | $6.7 \cdot 10^{-8}$ | $4.1 \cdot 10^{-7}$ | $1.3 \cdot 10^{-2}$ | 1 |
| | df64-sums | 6.6 ms | 7.7 ms | 1.1× | $2.4 \cdot 10^{-8}$ | $2.8 \cdot 10^{-7}$ | $1.3 \cdot 10^{-2}$ | 1 |
| | **df64** | 9.6 ms | 10.2 ms | 1.7× | $2.7 \cdot 10^{-15}$ | $1.7 \cdot 10^{-14}$ | $6.0 \cdot 10^{-14}$ | 0 |
| 2048² | CPU, rayon ($f_{64}$) | 342 ms | | | reference | | | |
| | f32 | 26.2 ms | 30.0 ms | 1× | $6.7 \cdot 10^{-8}$ | $4.1 \cdot 10^{-7}$ | $7.6 \cdot 10^{-2}$ | 13 of 4.2 M |
| | df64-sums | 60.1 ms | 64.9 ms | 2.3× | $2.4 \cdot 10^{-8}$ | $2.8 \cdot 10^{-7}$ | $7.3 \cdot 10^{-2}$ | 9 |
| | **df64** | 87.0 ms | 88.6 ms | 3.3× | $2.7 \cdot 10^{-15}$ | $1.7 \cdot 10^{-14}$ | $7.2 \cdot 10^{-14}$ | 0 |
| 4096² | CPU, rayon ($f_{64}$) | 1414 ms | | | reference | | | |
| | f32 | 103 ms | 113 ms | 1× | $6.7 \cdot 10^{-8}$ | $4.1 \cdot 10^{-7}$ | $1.8 \cdot 10^{-1}$ | 45 of 16.7 M |
| | df64-sums | 241 ms | 253 ms | 2.3× | $2.4 \cdot 10^{-8}$ | $2.8 \cdot 10^{-7}$ | $1.7 \cdot 10^{-1}$ | 31 |
| | **df64** | 350 ms | 355 ms | 3.4× | $2.7 \cdot 10^{-15}$ | $1.7 \cdot 10^{-14}$ | $7.2 \cdot 10^{-14}$ | 0 |

(An earlier version of this table timed the CPU with the table build inside the loop, adding about 27 ms per call; the CPU now gets its table built outside the timing, as the GPU always did.)

**No regression of the f32 path:** `gpu_profile` at 2048² (its own image, phase only) takes 15.2 ms both at the last commit (`c912735`, before any of this work) and now with `PRECISION=f32` (three alternating runs each: 15.2 / 15.2 / 15.1 against 15.2 / 15.2 / 15.5 ms); df64 85.7 ms on the same image.

Even in df64 the GPU is about 4× faster than the rayon CPU at 2048² and 4096², and its results agree with the CPU's to $10^{-13}$ rad in the worst case. In `f32` and `df64-sums`, the centres off by more than $10^{-3}$ are the selection and range-boundary near-ties described in the module docs.

The Criterion bench (`cargo bench -p app --bench precision`) gives the same ratios with more noise: at 2048², f32 24 ms, df64-sums 92 ms, df64 125 ms, CPU 551 ms. The machine was busy during that run.

**Where the time goes** (`PRECISION=… cargo run --release -p app --example gpu_profile --features progress`, 2048², GPU timestamps; ranges are over bands):

| pass | f32 | df64-sums | df64 |
|---|---|---|---|
| coarse | 0.4 ms | 3.4–4.8 ms | 3.5–7 ms |
| refine_select | 1.1–2.1 ms | 3.5–4.1 ms | 7–11 ms |
| fringe_rows | | | 1.2–4.8 ms |
| max_rows | 0.2–0.7 ms | | 0.5–1.3 ms |
| mmse | 1.3–2.2 ms | 3.2–4.6 ms | 6–11 ms |

The coarse atom sums grow most, about 10×, because there each point is a single addition and TwoSum turns it into about 10 operations. Turning the sums into exact 64-bit fixed-point integer sums (open item in `optimizations.md`) would target that pass.

## WebGPU in Deno (wgpu over Metal, the browser package)

Self-test: passed, TwoProd uses `fma`. Data: `docs/precision/deno_webgpu_{512,2048}.json` (`deno run --allow-read --allow-write binds/wasm/deno_check.js <size> <out.json>`). Deno 2.9.5. The image here is `deno_check.js`'s own noisy fringes, phase-only output; the CPU reference is the wasm CPU filter on 1 thread.

| size | precision | time | slowdown vs f32 | median | max | off by $\gt 10^{-3}$ |
|---|---|---|---|---|---|---|
| 512² | wasm CPU, 1 thread ($f_{64}$) | 168 ms | | reference | | |
| | f32 | 18.8 ms | 1× | $6.5 \cdot 10^{-8}$ | $1.1 \cdot 10^{-2}$ | 1 |
| | df64-sums | 39.3 ms | 2.1× | $2.4 \cdot 10^{-8}$ | $1.6 \cdot 10^{-3}$ | 1 |
| | **df64** | 41.2 ms | 2.2× | $3.6 \cdot 10^{-15}$ | $9.6 \cdot 10^{-14}$ | 0 |
| 2048² | wasm CPU, 1 thread ($f_{64}$) | 2804 ms | | reference | | |
| | f32 | 40.8 ms | 1× | $6.5 \cdot 10^{-8}$ | $1.6 \cdot 10^{-1}$ | 28 of 4.2 M |
| | df64-sums | 386 ms | 9.5× | $2.4 \cdot 10^{-8}$ | $8.4 \cdot 10^{-2}$ | 15 |
| | **df64** | 405 ms | 9.9× | $3.6 \cdot 10^{-15}$ | $1.2 \cdot 10^{-13}$ | 0 |

The accuracy matches native exactly. The cost does not. On the same GPU, df64 costs about 100 ms per Mpixel under Deno against about 21 ms natively. The time grows linearly with the pixel count: 42, 69, 112, 234 and 405 ms at 512², 768², 1024², 1536² and 2048². The cost is therefore in the kernels, not in fixed per-call overhead. In `f32` the gap is only 1.5×.

The self-test passes with `fma` here too, so the Dekker split is not the cause. Candidates not yet checked are bounds checks, naga's loop bounding, and other Metal compile options in Deno's wgpu build. **On WebGPU the default df64 is 10× the cost of f32**, so a web caller who does not need $10^{-14}$ rad should set `precision = "f32"`. The demo (`binds/wasm/www`) now offers all three modes.

## Architectures not measured

| architecture | status |
|---|---|
| CPU, sequential / rayon ($f_{64}$) | measured above: this is the reference, not a precision mode |
| Native Vulkan | not available here (no MoltenVK). On a Linux or Windows machine: `WGPU_BACKEND=vulkan cargo run --release -p app --example precision_bench` |
| Native DX12 | not available here (needs Windows): `WGPU_BACKEND=dx12 …` |
| WebGPU in Chrome (Dawn/Tint) | Chrome is not installed here. Dawn compiles WGSL with its own compiler (Tint), so the self-test matters most there. Run `wasm-pack test --headless --chrome` in `binds/wasm` (`gpu_matches_cpu` covers every mode) |
| WebGPU in Safari | Safari is installed, but WebDriver automation is off: `sudo safaridriver --enable` turns it on, then `wasm-pack test --safari` |
| WebGPU in Firefox | Headless Firefox here has no WebGPU: `gpu_matches_cpu` skips itself. The CPU path and the threaded build pass (`browser_check.py`, `demo_check.py`) |

`scripts/precision_bench.py --run` reruns everything that is reachable and redraws the plot. Its results for other machines can be added to `docs/precision/` as new JSON files.

## Noise lookup table

*This section describes the PCHIP table, now deprecated; the default Chebyshev table is described [below](#chebyshev-table-default-since-2026-12-24).*

The table's size $n$ is configurable (`NoiseConfig::table_size`, Python `table_size=`, WASM `tableSize`). By default it is 1024, and 256 for the `f32` GPU, whose own rounding (about $6 \cdot 10^{-8}$) hides anything finer. The slopes are now fourth-order central differences, so the error falls as $n^{-4}$. Worst case over $\vert\rho\vert$ (dense samples inside the intervals) and build time:

| $n$ | $\psi_\xi$ (rad) | $\sigma_v^2$ (rel.) | build, $L = 1$ | $L = 4$ | $L = 16$ |
|---|---|---|---|---|---|
| 256 | $5.5 \cdot 10^{-8}$ | $3.7 \cdot 10^{-8}$ | 5.7 ms | 6.9 ms | 11.1 ms |
| 1024 (default) | $2.1 \cdot 10^{-10}$ | $1.6 \cdot 10^{-10}$ | 19.4 ms | 27.1 ms | 35.8 ms |
| 4096 | $8.7 \cdot 10^{-13}$ | $2.4 \cdot 10^{-12}$ | 78.4 ms | 104 ms | 143 ms |

Before this change, with $n = 256$ and second-order slopes, the error was about $4 \cdot 10^{-6}$ rad.

### What the larger table costs at run time

The lookup is $O(1)$ (an index from $\arcsin\vert\rho\vert$, then one cubic), so $n$ changes only the size of the arrays: 29.4 ns per CPU lookup at 256, 1024 and 4096 alike. The whole filter, with the tables built outside the timing and the sizes interleaved in each repetition (`cargo run --release -p app --example table_cost`; wasm and WebGPU with `FilterOptions.tableSize` in Deno):

| architecture | 2048², $n = 256$ | $n = 1024$ | $n = 4096$ |
|---|---|---|---|
| native CPU, rayon | 342.3 ms | 339.2 ms (−0.9 %) | 339.6 ms (−0.8 %) |
| native Metal, f32 | 26.53 ms | 26.58 ms (+0.2 %) | 26.79 ms (+1.0 %) |
| native Metal, df64 | 87.04 ms | 87.07 ms (+0.0 %) | 88.23 ms (+1.4 %) |
| wasm CPU, 1 thread | 2779 ms | 2761 ms (−0.7 %) | 2763 ms (−0.6 %) |
| WebGPU (Deno), f32 | 36.9 ms | 38.2 ms (+3.5 %) | 38.1 ms (+3.2 %) |
| WebGPU (Deno), df64 | 400.4 ms | 399.5 ms (−0.2 %) | 400.1 ms (−0.1 %) |

At 512² the differences are between −9 % and +5.5 % in both directions, which is noise on a 5–40 ms measurement. **The table size has no measurable run-time cost on any architecture.** The table (8 arrays of $n + 5$ values in df64, 32 KiB at $n = 1024$) stays in the GPU's caches.

**The cost is the one-off build**, paid once per noise setting ($L$, model, $\xi$, $n$):

| build, $L = 4$ | $n = 256$ | $n = 1024$ (default) | $n = 4096$ |
|---|---|---|---|
| native | 6.9 ms | 25.4 ms | 101.5 ms |
| wasm, 1 thread (Deno) | 71 ms | 281 ms | 1141 ms |

Natively that is negligible. In the browser, the first call for each new $L$ now waits about 210 ms longer than before, unless it runs on the f32 GPU, which keeps $n = 256$. Later calls reuse the cached table. A browser caller who wants a fast first call can set `tableSize = 256`: its error, $5.5 \cdot 10^{-8}$ rad, is still below what the f32 GPU itself rounds to.

### Chebyshev table (default since 2026-12-24)

The PCHIP table above is now **deprecated**, kept for benchmarks (`interpolation = "pchip"`). The default is a piecewise Chebyshev table: degree 16 on adaptive intervals in $\varphi$, on the scaled curves $\psi_\xi/\sqrt{1-\vert\rho\vert^2}$ and $\sigma_v^2/\psi_\xi^2$. Its error equals that of an $f_{64}$ direct solve (details in [`optimizations.md` §31](optimizations.md)). `table_size` has no effect on it.

| $L$ | 1 | 4 | 16 | 80 | 128 | 1000 |
|---|---|---|---|---|---|---|
| max rel. error vs direct | $4 \cdot 10^{-15}$ | $4 \cdot 10^{-15}$ | $4 \cdot 10^{-15}$ | $5 \cdot 10^{-15}$ | $5 \cdot 10^{-15}$ | $7 \cdot 10^{-14}$ |
| intervals | 7 | 9 | 11 | 16 | 16 | 20 |

Cost against PCHIP 1024. Timings are from 10 threads; a single-threaded benchmark was running on the 11th core, so they are somewhat noisy.

| | Chebyshev | PCHIP 256 | PCHIP 1024 |
|---|---|---|---|
| build, $L = 4$ (native) | 8.3 ms (embedded: 0.035 ms) | 9.3 ms | 35.9 ms |
| lookup, from another crate | 40.2 ns | | 34.8 ns |
| 512², CPU / f32 / df64 | 22.61 / 5.59 / 7.91 ms | 22.39 / 5.75 / 7.77 ms | 22.63 / 5.48 / 8.16 ms |
| 2048², CPU / f32 / df64 | 357.4 / 27.10 / 90.58 ms | 354.7 / 27.25 / 88.20 ms | 353.7 / 27.10 / 87.60 ms |

The filter times differ by at most 3.4 %, in both directions, which is within the noise. The f32 GPU reads the same Chebyshev table: it is small enough, and the shader rounds anyway.

`precision_bench 512 2048` with the Chebyshev table: 2048² CPU 358.3 ms; f32 27.9 ms (median $6.2 \cdot 10^{-8}$); df64-sums 63.0 ms; df64 89.7 ms, median $2.7 \cdot 10^{-15}$, p99 $1.6 \cdot 10^{-14}$. The df64 maximum is $4.5 \cdot 10^{-8}$ (before: $7 \cdot 10^{-14}$). It comes from a single pixel where a near-tie in the $\sigma$-range test went the other way, and no pixel is off by more than $10^{-3}$.

### Real scenes, GPU df64 (Full), old against new table

Whole images, uncropped (`CPU=0 real_data <scene> 99999`, Metal, M3 Pro). Old is commit 63a5bf5 (PCHIP $n = 1024$); new is the Chebyshev table. The two were run alternately, twice each; the table gives the best of 5 warm calls in either round. The noise statistics are built outside the timing.

| scene | outputs, coherence | old | new | difference |
|---|---|---|---|---|
| Sentinel-1 Alps 2688×3888, $L = 80$ | phase, raster | 251.1 ms | 257.1 ms | +2.4 % |
| | all, raster | 255.4 ms | 262.9 ms | +2.9 % |
| | phase, local | 231.5 ms | 239.0 ms | +3.2 % |
| NISAR swiss_alps 9120×10547, $L = 30$ | phase, raster | 2534.6 ms | 2582.9 ms | +1.9 % |
| | all, raster | 2624.9 ms | 2680.4 ms | +2.1 % |
| | phase, local | 2206.4 ms | 2287.4 ms | +3.7 % |
| noise statistics, once | | 45–67 ms (build) | 0.1–1.8 ms (embedded) | |

All 12 pairs are slower, so the 2–4 % is real, unlike the ±3 % at 2048² above, where both signs occurred. It is the df64 lookup: a df64 $\arcsin$ and two degree-16 Horner sums instead of one cubic.

### Precomputed tables, and the page cost in WebAssembly

The Chebyshev tables for Lee, $\xi = 0.9$, $L = 1..32$, 36, 40, 45, 48, 50, 60, 64, 80, 90, 100, 120, 128 are embedded in the library (feature `precomputed-tables`, on by default; `precomputedLooks()` in wasm lists them). Other $L$, $\xi$ or models build at run time.

Single-threaded wasm package, before and after:

| `insar_phase_filter_bg.wasm` | raw | gzip | brotli |
|---|---|---|---|
| before (HEAD, PCHIP) | 1 083 368 B | 290 442 B | 177 215 B |
| Chebyshev, tables off | 1 141 560 B | 312 481 B | 193 590 B |
| Chebyshev, tables embedded (shipped) | 1 302 336 B | 412 957 B | 279 242 B |

GitHub Pages serves gzip, so the page downloads 122 KB more. `WebAssembly.compile` plus `init` stayed at ≈ 0.9 ms + 2.7 ms in Deno for all three builds.

First filter call (512², Deno, best of 3); the table build is included:

| first call | before | tables off | embedded |
|---|---|---|---|
| $L = 4$ | 291 ms | 86 ms | 7 ms (mostly first-call warm-up) |
| $L = 16$ | 363 ms | 101 ms | 0.08 ms |
| $L = 128$ | 720 ms | 204 ms | 0.01 ms |
| $L = 4.5$ (not embedded) | 287 ms | 76 ms | 79 ms |

Page ready in headless Firefox (`demo_check.py --pages`, 3 runs): 207–221 ms before against 213–229 ms with the tables, i.e. +5 ms (≈ 2 %). The example's first filter went from 1.3 s to 1.1 s. **The gate (+10 % or +100 ms on page ready) was not reached, so the tables stay embedded in the .wasm** rather than being fetched lazily.

## Conclusions

- **df64 is worth its default natively.** On Metal it costs 3.3×, the result agrees with the CPU to $3 \cdot 10^{-15}$ rad (median), every near-tie is decided as on the CPU, and it is still about 4× faster than the rayon CPU.
- **On WebGPU it costs 10×** on the same hardware for a reason not yet found. The binding keeps df64 as the default, for consistency with the native and Python APIs, but the demo and the docs point to `f32` for speed.
- **`df64-sums` is a weak middle point.** It costs two thirds of full df64 and barely improves on `f32`, because its error is set by its per-point $f_{32}$ angles ($2.4 \cdot 10^{-8}$ against $7 \cdot 10^{-8}$, and still 9 near-tie differences at 2048²). It is kept for comparison.
- **The finer table is free at run time** on every architecture (within ±1.5 % at 2048², i.e. noise). Natively its build costs 18 ms more per noise setting. In single-threaded wasm it costs 210 ms more, once per $L$.
- **The Chebyshev table is as precise as a per-pixel $f_{64}$ solve** ($\le 5 \cdot 10^{-15}$ for $L \le 128$) at the lookup cost of PCHIP; on the GPU in df64 the whole filter is 2–4 % slower on full real scenes. The tables precomputed for the common $L$ remove the build entirely: the first wasm call for those $L$ is 0.3–0.7 s faster, for 122 KB more gzip download and +5 ms page ready.
