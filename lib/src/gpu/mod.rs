//! Native GPU kernels (feature `gpu`) on [wgpu](https://wgpu.rs) (Metal / Vulkan / DX12): the window
//! selection ([`sar_filter_gpu`], the whole of [`sar_filter`](crate::sar_filter)) and the full filter
//! ([`lee2020_filter_gpu`], the whole of [`lee2020_filter`](crate::lee2020_filter): selection, centre
//! revision, sigma range and MMSE), as WGSL compute passes with the data on the device from $z$ to
//! the result.
//!
//! # Why a custom sparse kernel instead of a convolution
//!
//! A tensor framework (the removed Burn backend, see `optimizations.md`) evaluates every window
//! mean as a dense $N \times N$ convolution. For $N = 11$ that is
//! $28 \times 121 \times 2 \approx 6800$ multiply-adds per pixel (25 windows padded to 28
//! channels, real and imaginary part), although the windows are sparse. The CPU kernel only
//! reads the points of each window:
//!
//! $$U + \vert S\_1(\theta\_{q\_0}) \vert = 121 + 33 = 154 \text{ reads per pixel} \quad (N = 11,\ w = 3),$$
//!
//! where $U$ is the union of the 4 sectors and $\Omega$, read once thanks to the shared-point
//! atoms of the coarse step ([`coarse`](crate::model::coarse)) (instead of $4 \vert K\_s \vert + \vert \Omega \vert = 269$).
//!
//! This kernel does the same as the CPU on the GPU: it walks the **same point lists** (the
//! atoms and [`WindowSet::iter_win`] lists of the window set, expanded once on the host) in the
//! **same order**, and only for the one strip $q^\*$ that is actually needed instead of all $m$.
//!
//! **Any window set:** the lists, $q\_0(s)$ ([`WindowSet::pre_window`]), $e^{jk\gamma\_s}$ and the
//! IDW mode ([`WindowSet::idw_angle`], a uniform flag: $k = 2$ and $\bmod m$, or $k = 1$ and the
//! closest window without wrap) come from the host, so vieira's windows and the paper's
//! ([`LEE2020`](crate::model::lee::LEE2020)) run on the same shader.
//!
//! # Passes
//!
//! For a band of input rows (see [Tiling](#tiling)), with $z$ uploaded once as
//! $(\Re z, \Im z) \in f\_{32}^2$ (as df64 pairs in the df64 modes, see [Precision](#precision);
//! the passes below describe the $f\_{32}$ kernels, the df64 ones follow the same steps):
//!
//! 1. **`phasor`**, one invocation per pixel: $e^{j\psi}$ is computed **on the device**,
//!
//!    $$e^{j\psi} = \frac{z}{\vert z \vert} = \frac{z / a}{\vert z / a \vert},
//!      \quad a = \max(\vert \Re z \vert, \vert \Im z \vert), \qquad e^{j\psi} = 1 \text{ if } z = 0.$$
//!
//!    This equals $\cos\psi + j \sin\psi$ with $\psi = \arg z$ (the CPU's `gen_phase` then
//!    `e_pow_phase`) without any trigonometry, and so without the GPU's approximate
//!    `atan2` / `cos` / `sin`. Scaling by $a$ keeps $\vert z/a \vert^2 \in [1, 2]$, so no finite $z$
//!    overflows or underflows in $f\_{32}$. $z = 0$ maps to $1$ because $\arg 0 = 0$ on the CPU.
//! 2. **`coarse_step`**, one invocation per map centre (the $h + 2e$ rows the IDW needs), exactly
//!    the coarse kernel ([`coarse::narrow_down_with`](crate::model::coarse::narrow_down_with)):
//!    every atom $A\_m$ (the points in exactly the windows of mask $m$) is summed once and added
//!    to the sums of its windows, giving $\Sigma\_s$ for the 4 sectors and $\Sigma\_\Omega$;
//!    $h\_s^2 = \vert \Sigma\_s / \vert K\_s \vert \vert^2$, $\hat s = \arg\max\_s h\_s^2$ with the lowest
//!    $s$ winning ties. Writes $(\hat s, h, h\_\Omega^2)$ per centre (the coarse map).
//! 3. **`max_rows`**, one invocation per map centre: the row maximum
//!    $\max\_{\vert\Delta x\vert \le r} h\_{i, j + \Delta x}$ over valid neighbours (first half of the
//!    separable $N \times N$ maximum $\mathrm{Max}\_c$).
//! 4. **`refine_select`**, one invocation per output centre: $\mathrm{Max}\_c$ = the maximum of
//!    $N$ row maxima, then the IDW weights $W\_s$ (eqs. 8–11), $q^\*$, its strip sum $h\_{q^\*}^2$,
//!    and $\hat q = q\_\Omega$ if $h\_\Omega^2 > h\_{q^\*}^2$, else $q^\*$
//!    ([`select::select_unchecked`](crate::model::select::select_unchecked)).
//!
//! The selection alone reads the 7 fields of a centre back (16 bytes: the four window indices
//! packed into one word, one byte each), widened to [`Selected`];
//! the full filter instead runs two more passes on them and reads back only the result planes:
//!
//! 5. **`fringe_rows`** (`mmse.wgsl`, adaptive strip width only): row sums of the phasor
//!    products used by the fringe-rate estimate $\hat k$ (first half of a separable sum);
//! 6. **`mmse`** (`mmse.wgsl`), one invocation per centre, see [The MMSE pass](#the-mmse-pass).
//!
//! **Generated shader code.** The window set is known on the host, so the per-set parts of
//! the kernels are emitted as WGSL text and compiled once per set (cached in the [`Gpu`]):
//! `coarse_step` gets one straight-line sum per atom, `refine_select` an unrolled interior
//! IDW loop with the weights $1/r$ as literal constants (`bitcast<f32>` of their bits, so they
//! equal the table exactly), and `mmse` the Batcher comparator network of the revision for
//! $K \in \\{3, 5\\}$ (the comparator list of the CPU's `Network` sorter). The reason is that a
//! private array indexed by a variable is spilled out of registers on the GPU; constant
//! indices and named accumulators keep everything in registers.
//!
//! # The MMSE pass
//!
//! [`lee2020_filter_gpu`] adds a fourth pass that reads the selection record of its centre (the
//! window $\hat q$ and $h\_{\hat q}$), the phasors $u\_k = e^{j\psi\_k}$ already on the device and the
//! noise table, and writes $\hat\psi\_x$ and, if asked for ([`Outputs::All`]), $b$, $\vert\rho\vert$
//! and $n$, each as its own plane of $f\_{32}$ / $u\_{32}$ ([`FilteredPlanes`]; [`Outputs::PhaseOnly`]
//! reads back 4 bytes per centre instead of 16). Per centre $c$ (the CPU's [`mmse`](crate::model::mmse) step by step):
//!
//! 1. **Noise statistics.** $\rho$ = the coherence raster at $c$ (uploaded in $f\_{32}$, sliced
//!    per band like $z$) or $h\_{\hat q}$; $(\psi\_\xi, \sigma\_v^2)$ from the table of
//!    [`NoiseTable`](crate::noise::NoiseTable), uploaded once as 4 arrays (values and slopes of
//!    $\psi\_\xi$ and $\sigma\_v^2$), with the CPU's index map and monotone cubic Hermite formula:
//!
//!    $$t = \frac{n \arcsin(\min(\vert\rho\vert, \rho\_{max}))}{\arcsin\rho\_{max}} + 2, \quad
//!      i = \lfloor t \rfloor,\ s = t - i, \quad
//!      f(t) = h\_{00}(s) y\_i + h\_{10}(s) d\_i + h\_{01}(s) y\_{i+1} + h\_{11}(s) d\_{i+1}.$$
//!
//!    A [`NoiseStats`] without a table (direct integration) is tabulated once for the GPU.
//! 2. **Anchor.** $A = e^{j\varphi\_0}$, $\varphi\_0 = \arg \sum\_{3 \times 3} u\_k$ ($0$ for a zero sum,
//!    as `atan2(0, 0)` on the CPU).
//! 3. **No absolute phase.** Every angle is taken relative to a phasor,
//!    $\arg(u\_k \bar A) = \operatorname{wrap}(\psi\_k - \varphi\_0)$, which is the CPU's wrapped
//!    $f\_{64}$ difference; the result is $\varphi\_0$ + a relative value, wrapped to $(-\pi, \pi]$.
//! 4. **Revision** (Sec. II-B, when the options use it; $K$ is compiled into the pipeline, one
//!    per $K \in \\{0, 3, 5, 7, 9, 11\\}$, built on first use; $K = 3, 5$ use a generated sorting
//!    network, the larger $K$ the rank counting below): $d\_k = \arg(u\_k \bar u\_c)$ over the
//!    $K \times K$ window with $d\_c = 0$ exactly. The centre is singular iff
//!    $\\#\\{d\_k \le 0\\} \le t$ or $\\#\\{d\_k \ge 0\\} \le t$ (that is $\psi\_c \lt \tilde\psi\_{(t+1)}$ or
//!    $\psi\_c > \tilde\psi\_{(n-t)}$), and then $\tilde\psi\_c = \psi\_c + \frac{1}{n - 2t}\sum\_{t \le \mathrm{rank}\_k \lt n - t} d\_k$.
//!    The ranks are counted ($\mathrm{rank}\_k = \\#\\{l : d\_l \lt d\_k \text{ or } (d\_l = d\_k, l \lt k)\\}$,
//!    $O(n^2)$, 81 comparisons for $3 \times 3$) instead of sorting: no data-dependent swaps.
//! 5. **Sigma range and MMSE** (eqs. 3–7) as on the CPU, in the anchor's frame: anchor offset
//!    $\alpha$ and range centre $\delta$ from the [`MmseVariant`], $d\_k = \operatorname{wrap}(\arg(u\_k \bar A) - \alpha)$
//!    kept iff $\delta - \psi\_\xi \lt d\_k \le \delta + \psi\_\xi$, then $n$, $\sum d$, $\sum d^2$ (and
//!    $\sum u\_k$ for the complex mean), $b = \max(0, (\mathrm{var} - \sigma\_v^2)/\mathrm{var})$ and
//!    $\hat\psi\_x = \operatorname{wrap}(\varphi\_0 + m + b \operatorname{wrap}(\psi\_c - m))$.
//!
//! **Agreement with the CPU** (tests: 4 variants × 2 centre values × 3 window sets, near-uniform
//! noise, every revision side, coherence raster): in $f\_{32}$ the median
//! $\vert\Delta\hat\psi\vert \approx 6 \times 10^{-8}$ rad and **no** centre off by more than
//! $10^{-3}$ rad on the test images; on a 2048² image 16 of 4.2 M centres (selection or
//! range-boundary near-ties) were. In the default df64 mode the median is
//! $\approx 3 \times 10^{-15}$ rad, the maximum $\lesssim 3 \times 10^{-13}$, and no decision differs
//! (see [Precision](#precision)).
//!
//! **Pitfall found on the way:** $\arg(u\_c \bar u\_c)$ is not exactly $0$ on the GPU: the
//! compiler fuses $y x - x y$ into an `fma`, leaving a $\pm 10^{-8}$ residual that moved the
//! centre out of $\\#\\{d \ge 0\\}$ and flipped the rank test at 11 % of the centres. The centre's
//! $d\_c$ is therefore set to $0$ explicitly.
//!
//! **Cost:** see [Performance notes](#performance-notes). At 2048² (vieira 9×9, adaptive
//! width, phase only) the whole call takes about 15 ms in $f\_{32}$ on synthetic fringes and
//! about 21 ms on real interferograms, about 85 ms in the default df64, versus about 300–370 ms
//! for the rayon CPU filter.
//!
//! # Precision
//!
//! Most GPUs (Metal included, and WebGPU everywhere) have no $f\_{64}$, while the CPU paths are
//! $f\_{64}$. The kernels come in three arithmetics ([`GpuPrecision`], set per context with
//! [`Gpu::set_precision`] or per call with the `*_with_precision` functions):
//!
//! | mode | what is df64 | median $\vert\Delta\hat\psi\vert$ | off by $\gt 10^{-3}$ (2048²) | time, 2048² (M3 Pro) |
//! |---|---|---|---|---|
//! | `F32` | nothing | $7 \times 10^{-8}$ | 13 of 4.2 M | 26.2 ms |
//! | `Df64Sums` | the input, phasors, every sum, comparison and the result | $2.4 \times 10^{-8}$ | 9 | 60.1 ms (2.3×) |
//! | `Df64Full` (default) | everything, the per-point angles included | $2.7 \times 10^{-15}$ | 0 | 87.0 ms (3.3×) |
//!
//! (vieira 9×9, adaptive width, phase only, end to end, `app/examples/precision_bench.rs`; the
//! rayon CPU filter takes 342 ms. Per architecture, WebGPU included, see `precision.md`.)
//!
//! **df64.** A value is an unevaluated pair $x = x\_h + x\_l$ of $f\_{32}$ with
//! $\vert x\_l \vert \le \tfrac12 \operatorname{ulp}(x\_h)$, about 48 significant bits (the exponent range
//! stays that of $f\_{32}$). The operations ([`df64`], `df64.wgsl`) are built on the error-free
//! transforms
//!
//! $$s + e = a + b \\;\text{(TwoSum: } s = a \oplus b,\\ \beta = s \ominus a,\\ e = (a \ominus (s \ominus \beta)) \oplus (b \ominus \beta)\text{)},
//!   \qquad p + e = a b \\;\text{(TwoProd: } p = a \otimes b,\\ e = \operatorname{fma}(a, b, -p)\text{)},$$
//!
//! with a Dekker / Veltkamp split ($2^{12} + 1$) when `fma` is not fused on the device. Division
//! and square root take one Newton step on the $f\_{32}$ estimate. Angles: $\operatorname{atan2}$
//! is the $f\_{32}$ estimate $\theta\_0$ plus one correction,
//! $\theta = \theta\_0 + \frac{y \cos\theta\_0 - x \sin\theta\_0}{x \cos\theta\_0 + y \sin\theta\_0}$, with
//! $\sin$ / $\cos$ from a df64 Taylor series after a reduction by $\pi/2$; $\arcsin\rho = \operatorname{atan2}(\rho, \sqrt{1 - \rho^2})$
//! for the table index. The df64 kernels take the phases as absolute values
//! $\psi\_k = \operatorname{atan2}(\Im u\_k, \Re u\_k)$, computed once per pixel in the phasor pass,
//! and wrap their differences, as the CPU does (the $f\_{32}$ kernels instead stay relative to
//! a phasor, step 3 of the MMSE pass). The result comes back as two planes,
//! [`FilteredPlanes::phase`] $= x\_h$ and [`FilteredPlanes::phase_lo`] $= x\_l$
//! ([`FilteredPlanes::phase_f64`] joins them). The noise table goes up as hi / lo pairs of its
//! $f\_{64}$ values, so it limits nothing: $n = 1024$ by default, 256 in $f\_{32}$
//! ([`NoiseConfig::resolved_table_size`](crate::noise::NoiseConfig::resolved_table_size)).
//!
//! **Fast math.** wgpu compiles Metal shaders with fast math on, which may simplify
//! $(a \oplus b) \ominus a$ to $b$ and so turn $e$ into $0$. Every operand of the transforms is
//! passed through `opq(x)` = `bitcast<f32>(bitcast<u32>(x) ^ zero)`, where `zero` is a uniform that
//! is $0$ at run time: the compiler cannot prove the identity and keeps the operations (without
//! it the self-test fails on Metal, square root off by $10^{-13}$ instead of $10^{-16}$).
//!
//! **Self-test.** Before the first df64 run on a device ([`Gpu::df64_check`]) a small kernel
//! evaluates TwoSum and TwoProd (which must be exact) and the division, square root,
//! $\operatorname{atan2}$, $\sin$, $\cos$ on hard inputs, against $f\_{64}$ on the host (within
//! $10^{-13}$, $10^{-14}$ for the angles), first with `fma`, then with the split. If both fail,
//! the default df64 runs in $f\_{32}$ instead ([`Gpu::effective_precision`];
//! [`FilteredPlanes::precision`] tells) and an explicit df64 request is an error
//! ([`GpuError::Df64Unsupported`]).
//!
//! **What remains in `Df64Sums`.** Its per-point angles (range test, revision ranks, fringe
//! rate, IDW weights) are $f\_{32}$, so its median is still $\approx 10^{-8}$ and it keeps most
//! near-tie differences, at two thirds of the full cost: it is a weak middle point, kept for
//! comparison.
//!
//! **In $f\_{32}$** the algorithm and the summation order are those of the CPU, so the only
//! difference is rounding:
//!
//! * the phasor differs by $\lesssim 10^{-7}$ per component;
//! * a sum of $n \le 61$ unit phasors has an absolute error $\lesssim n\\,\varepsilon\_{32}$, so
//!   $h$ and $h^2$ agree with the CPU to $\approx 10^{-6}$;
//! * a decision (sector, $\Omega$ vs. strip) can differ only where the two competing $h^2$
//!   are that close on the CPU too. The tests check this: every disagreement must be such a
//!   near-tie.
//!
//! # Tiling
//!
//! Storage buffers have a size limit ([`wgpu::Limits::max_storage_buffer_binding_size`]).
//! The image is processed in bands of $h$ output rows, each reading its $h + 2e$ input rows,
//! with $h$ at most what the limits allow. The full filter also splits the image into bands of
//! about `OVERLAP_ROWS` rows (512 natively, one band on WebGPU), so that the host's work on one
//! band overlaps the GPU passes of the next. Every centre runs the same kernel whatever the
//! banding, so the result does not depend on it (checked by the tests).
//!
//! # Async core, native wrappers, WebGPU
//!
//! The band loop is an `async fn`: after each band's submission it awaits the `map_async` of the
//! readback buffer. Natively the device is first polled for **that** submission
//! (`PollType::Wait { submission_index }`), so the await completes at once, and the public
//! functions ([`sar_filter_gpu`], [`lee2020_filter_gpu`], [`Gpu::new`]) run the future to
//! completion on the calling thread. On `wasm32` (WebGPU) a page may never block, so only the
//! futures exist ([`sar_filter_gpu_async`], [`lee2020_filter_gpu_async`], [`Gpu::new_async`]);
//! the browser runs the mapping callback and resumes the task. Same shaders, same results.
//!
//! # Performance notes
//!
//! Measured on an Apple M3 Pro, 2048², vieira 9×9, adaptive width (`app/examples/gpu_profile.rs`,
//! GPU timestamps under feature `progress`; details and the full history in `optimizations.md`,
//! §22–24, §27). End to end, phase only: 75 ms at first, 18 ms after §23, 13.8 ms with the
//! generated strip switches, 15.3 ms without them, which real data needs (see *Real data*).
//!
//! * **Host side (75 → 42 ms).** Device buffers are pooled in the [`Gpu`] and reused across
//!   calls and bands ([`Gpu::release_buffers`] frees them); the input goes up by
//!   `queue.write_buffer`; the result comes back as planes, so no 168 MB array of records has
//!   to be page-faulted in and widened (that, not the copy, was the cost).
//! * **Kernels (36.4 → 12.8 ms GPU time).** In order of gain: named accumulators instead of
//!   indexed private arrays in `coarse_step`, the separable `fringe_rows` and `max_rows` passes,
//!   the generated revision network, generated atom sums, and the unrolled IDW loop. Per pass
//!   after that: phasor 0.5, coarse 1.4, max_rows 0.7, refine_select 4.2, fringe_rows 0.9,
//!   mmse 5.0 ms.
//! * **Strips compiled in, band overlap (18.0 → 13.8 ms end to end).**
//!   - `refine_select`'s strip sum as a generated `switch` with constant offsets: 4.23 →
//!     3.74 ms on synthetic fringes, but 4–5 % slower end to end on real interferograms (full
//!     swiss_alps 428 → 448 ms), so it was removed again (see below).
//!   - The MMSE window loop gets the same treatment for a fixed width (`mmse_points`). For the
//!     adaptive width a nested `switch` won on synthetic fringes (4.97 → 4.20 ms) but more than
//!     doubled the time on real interferograms, so the adaptive width keeps the generic loop (see
//!     below).
//!   - Bands are pipelined (band $i + 1$ is submitted before band $i$ is read back): 16.9 →
//!     13.8 ms.
//!   - The selection record is packed into 16 bytes (neutral).
//! * **Real data.** On real interferograms (`app/examples/real_data.rs`) neighbouring centres
//!   choose different windows and widths far more often than on synthetic fringes, and divergent
//!   `switch` cases run one after the other. With the generic loop for the adaptive width,
//!   2048² crops of swiss_alps / Sentinel-1 take 21.5 / 21.1 ms (were 49.2 / 44.6 ms with the
//!   nested switch), and the full 96 Mpx swiss_alps interferogram 448 ms (was 1141 ms); with the
//!   generic strip loop in `refine_select` as well, 428 ms.
//! * **What did not help:** a `switch` over the adaptive strips in `mmse`, flat (4.97 →
//!   6.42 ms on synthetic fringes) or nested by width (faster on synthetic fringes, 2.1–2.5×
//!   slower on real data: neighbouring threads take different cases, which run serially), the
//!   same for `refine_select`'s strips (4–5 % slower on real data), band overlap for the
//!   selection only (27.3 → 29.5 ms), an `f16` upload (upper bound measured by uploading
//!   half the bytes: 13.8 → 13.3 ms, not worth the accuracy), a 16×16 workgroup tile of
//!   $e^{j\psi}$ for `coarse_step` (13.1 → 13.4 ms: the caches already serve the shared reads),
//!   named $W\_s$ sums in the IDW
//!   (no gain, reverted), a parallel decode of the records (12.2 → 12.6 ms: the cost was the page
//!   faults, removed by the planes), and earlier the shared-point atoms on their own (no change
//!   while the run was transfer-bound).
//! * Raw Vulkan instead of wgpu was considered and rejected: wgpu already runs on native
//!   Metal / Vulkan / DX12 and on WebGPU, and a different API cannot reduce transfer time.

use std::future::Future;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
#[cfg(feature = "ablation")]
use std::sync::atomic::AtomicU16;

pub mod df64;
pub use df64::{Df64Check, GpuPrecision};
mod ablation;
#[cfg(feature = "ablation")]
pub use ablation::GpuAblation;
#[cfg(not(feature = "ablation"))]
use ablation::GpuAblation;

use ndarray::Array2;
use num_complex::Complex;
use num_traits::Float;
use rayon::prelude::*;
use wgpu::util::DeviceExt;

use crate::model::coarse::Narrowed;
use crate::model::lee::revise::{REVISE_SIZES, default_trim};
use crate::model::mmse::{CentreValue, Filtered, MmseVariant};
use crate::noise::NoiseStats;
use crate::{Cancelled, FilterOptions};
use crate::model::select::Selected;
use crate::model::vieira::ATOM_MASKS;
use crate::model::windows::{IdwAngle, WindowSet};

/// WGSL source of the selection passes.
const SHADER: &str = include_str!("select.wgsl");
/// WGSL source of the MMSE pass, with placeholders `__KREV__` / `__NREV__` for the revision side.
const MMSE_SHADER: &str = include_str!("mmse.wgsl");
/// df64 versions of the two shaders (`__FULL__` for the mode; the library `df64.wgsl` prepended).
const SHADER_DF: &str = include_str!("select_df64.wgsl");
const MMSE_SHADER_DF: &str = include_str!("mmse_df64.wgsl");
/// Revision sides with a compiled MMSE pipeline: 0 (none) and [`REVISE_SIZES`].
const KREVS: [usize; 6] = [0, 3, 5, 7, 9, 11];
/// Target output rows per band ([`bands`]): with two bands in flight, the host's upload, encoding
/// and readback of one band overlap the passes of the other. Measured (vieira 9×9 adaptive, phase
/// only, Apple M3 Pro), bands of ≈ 510 rows were best at 1024², 2048² and 4096² alike.
///
/// On WebGPU (`wasm32`) the largest bands are used instead: each awaited readback resolves only
/// at the implementation's next poll (≈ 13 ms in Deno), which costs more than the overlap gains
/// (Deno 2.9.5, 2048²: 103 ms with 4 bands, 58 ms with 1; not measured in a browser).
const OVERLAP_ROWS: usize = if cfg!(target_arch = "wasm32") { usize::MAX } else { 512 };

/// Workgroup sizes, matching `@workgroup_size` in the shader.
const PHASOR_WG: u32 = 256;
const SELECT_WG: u32 = 16;
/// Largest workgroup count per dispatch dimension guaranteed by WebGPU.
const MAX_GROUPS: u32 = 65535;
/// Bytes of one selection record (`Out` in the shader): the four window indices packed in one
/// word, then 3 × $f\_{32}$.
const OUT_BYTES: u64 = 16;
/// Bytes of one coarse-map record (`Coarse` in the shader), kept on the device: 4 × 4.
const COARSE_BYTES: u64 = 16;
/// The same records in the df64 shaders: selection 4 + 4 + 3 × 8, coarse 4 + 4 + 2 × 8.
const OUT_BYTES_DF: u64 = 32;
const COARSE_BYTES_DF: u64 = 24;

/// Per-precision record and element sizes (bytes) of the band buffers.
#[derive(Clone, Copy)]
struct Sizes {
    z: u64,
    u: u64,
    psi: u64,
    coarse: u64,
    out: u64,
    rmax: u64,
}

impl Sizes {
    const fn of(df: bool) -> Self {
        if df {
            Self { z: 16, u: 16, psi: 8, coarse: COARSE_BYTES_DF, out: OUT_BYTES_DF, rmax: 8 }
        } else {
            Self { z: 8, u: 8, psi: 0, coarse: COARSE_BYTES, out: OUT_BYTES, rmax: 4 }
        }
    }
}

/// Error creating the GPU context.
#[derive(Debug)]
pub enum GpuError {
    /// No adapter (GPU) is available.
    NoAdapter(String),
    /// The adapter refused to create a device.
    NoDevice(String),
    /// A df64 precision was requested, but the device failed the df64 self-test
    /// ([`df64`]); the reason of each variant tried.
    Df64Unsupported(String),
}

impl std::fmt::Display for GpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GpuError::NoAdapter(e) => write!(f, "no GPU adapter: {e}"),
            GpuError::NoDevice(e) => write!(f, "GPU device request failed: {e}"),
            GpuError::Df64Unsupported(e) => write!(f, "double-f32 arithmetic fails its self-test on this device: {e}"),
        }
    }
}

impl std::error::Error for GpuError {}

/// Runs a future to completion on this thread. wgpu's native futures resolve without an
/// executor once the device is polled, so a spinning poll loop is enough (no extra dependency).
/// Native only: a browser forbids blocking, so on `wasm32` only the `*_async` functions exist.
#[cfg(not(target_arch = "wasm32"))]
fn block_on<F: Future>(f: F) -> F::Output {
    let mut f = std::pin::pin!(f);
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    loop {
        if let std::task::Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::yield_now();
    }
}

/// Completion of a `map_async` readback, as a future: the callback stores the result and wakes
/// the task. Natively the band loop polls the device for the submission first, so the future is
/// ready at once; on WebGPU the browser runs the callback and the `await` yields to it.
type MapState = std::sync::Arc<std::sync::Mutex<(Option<Result<(), wgpu::BufferAsyncError>>, Option<std::task::Waker>)>>;
struct MapDone(MapState);

impl MapDone {
    /// Starts mapping `buf` for reading; natively waits for submission `idx` to finish.
    fn start(dev: &wgpu::Device, buf: &wgpu::Buffer, idx: wgpu::SubmissionIndex) -> Self {
        let state: MapState = std::sync::Arc::new(std::sync::Mutex::new((None, None)));
        let cb = state.clone();
        buf.map_async(wgpu::MapMode::Read, .., move |r| {
            let mut g = cb.lock().unwrap();
            g.0 = Some(r);
            if let Some(w) = g.1.take() {
                w.wake();
            }
        });
        #[cfg(not(target_arch = "wasm32"))]
        dev.poll(wgpu::PollType::Wait { submission_index: Some(idx), timeout: None }).expect("GPU poll failed");
        #[cfg(target_arch = "wasm32")]
        let _ = (dev, idx);
        Self(state)
    }
}

impl Future for MapDone {
    type Output = ();
    fn poll(self: std::pin::Pin<&mut Self>, cx: &mut std::task::Context<'_>) -> std::task::Poll<()> {
        let mut g = self.0.lock().unwrap();
        match g.0.take() {
            Some(r) => std::task::Poll::Ready(r.expect("GPU readback failed")),
            None => {
                g.1 = Some(cx.waker().clone());
                std::task::Poll::Pending
            }
        }
    }
}

/// GPU context: device, queue and the two compiled pipelines. Create it once and reuse it
/// (shader compilation and device creation cost tens of milliseconds).
pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    phasor: wgpu::ComputePipeline,
    /// `coarse_step` and `refine_select` with one window set's atoms and IDW weights compiled in
    /// ([`coarse_atoms`], [`refine_idw`]), per window set.
    set_gen: std::sync::Mutex<Vec<(Vec<i32>, [wgpu::ComputePipeline; 2])>>,
    max_rows: wgpu::ComputePipeline,
    /// Per-band buffers of finished calls, reused by the next ones (see [`Self::take`]).
    pool: std::sync::Mutex<Vec<wgpu::Buffer>>,
    /// MMSE pipelines (`mmse`, `fringe_rows`) per revision side ([`KREVS`]), compiled on first use.
    mmse: std::sync::Mutex<Vec<(Vec<i32>, (wgpu::ComputePipeline, wgpu::ComputePipeline))>>,
    /// Largest storage buffer, bytes (min of the binding and buffer size limits).
    max_buffer: u64,
    adapter: String,
    /// Requested [`GpuPrecision`] ([`GpuPrecision::code`]) and whether it was set explicitly.
    precision: AtomicU8,
    explicit: AtomicBool,
    /// Result of the df64 self-test, run on first use of a df64 mode.
    df64: std::sync::Mutex<Option<Df64Check>>,
    /// df64 `phasor` and `max_rows` per (mode, fma), compiled on first use.
    df_base: std::sync::Mutex<Vec<((u8, bool), [wgpu::ComputePipeline; 2])>>,
    /// Optimizations switched off for the leave-one-out benchmark ([`GpuAblation`] bits).
    #[cfg(feature = "ablation")]
    ablation: AtomicU16,
}

impl std::fmt::Debug for Gpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gpu").field("adapter", &self.adapter).field("max_buffer", &self.max_buffer).finish()
    }
}

impl Gpu {
    /// Picks the high-performance adapter (backends from `WGPU_BACKEND`, all by default) and
    /// compiles the shader. The device gets the adapter's own limits, so large images need few
    /// bands. Blocking wrapper of [`Self::new_async`] (native only).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new() -> Result<Self, GpuError> {
        block_on(Self::new_async())
    }

    /// [`Self::new`] as a future: the only way on WebGPU (`wasm32`), where nothing may block.
    pub async fn new_async() -> Result<Self, GpuError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() })
            .await
            .map_err(|e| GpuError::NoAdapter(e.to_string()))?;
        let limits = adapter.limits();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("sar_filter"),
                required_limits: limits.clone(),
                // per-pass GPU times for the `progress` report, where the adapter has them
                #[cfg(feature = "progress")]
                required_features: adapter.features() & wgpu::Features::TIMESTAMP_QUERY,
                ..Default::default()
            })
            .await
            .map_err(|e| GpuError::NoDevice(e.to_string()))?;

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("select.wgsl"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None, // derived from the bindings each entry point uses
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let (phasor, max_rows) = (pipeline("phasor"), pipeline("max_rows"));
        let max_buffer = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
        Ok(Self { device, queue, phasor, set_gen: Default::default(), max_rows, pool: Default::default(), mmse: Default::default(), max_buffer, adapter: adapter.get_info().name, precision: AtomicU8::new(GpuPrecision::default().code()), explicit: AtomicBool::new(false), df64: Default::default(), df_base: Default::default(), #[cfg(feature = "ablation")] ablation: AtomicU16::new(0) })
    }

    /// A buffer of at least `size` bytes with exactly `usage`: the smallest fitting one of the
    /// pool (taken out, so concurrent calls never share it), else a new one. Reusing the per-band
    /// buffers saves their allocation and wgpu's zero-initialisation on every call; they go back
    /// with [`Self::give`] when the call ends.
    fn take(&self, label: &'static str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
        let size = size.max(4).next_multiple_of(4);
        if self.abl().off(GpuAblation::G22A) {
            return self.device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false });
        }
        let mut pool = self.pool.lock().unwrap();
        let best = (0..pool.len()).filter(|&i| pool[i].usage() == usage && pool[i].size() >= size).min_by_key(|&i| pool[i].size());
        match best {
            Some(i) => pool.swap_remove(i),
            None => self.device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false }),
        }
    }

    /// Returns buffers from [`Self::take`] to the pool.
    fn give(&self, bufs: impl IntoIterator<Item = wgpu::Buffer>) {
        if self.abl().off(GpuAblation::G22A) {
            return; // no pool: the buffers are dropped
        }
        self.pool.lock().unwrap().extend(bufs);
    }

    /// The optimizations switched off ([`GpuAblation`]); always none without feature `ablation`,
    /// where the checks below are constant and compile away.
    #[inline]
    fn abl(&self) -> GpuAblation {
        #[cfg(feature = "ablation")]
        return GpuAblation(self.ablation.load(Ordering::Relaxed));
        #[cfg(not(feature = "ablation"))]
        GpuAblation::NONE
    }

    /// Switches GPU optimizations off for the following calls (leave-one-out benchmark only;
    /// [`GpuAblation::NONE`] restores the library). Pipelines are cached per setting.
    #[cfg(feature = "ablation")]
    pub fn set_ablation(&self, a: GpuAblation) {
        self.ablation.store(a.0, Ordering::Relaxed);
    }

    /// Frees the buffers kept for reuse (up to a few hundred MB after a large image).
    pub fn release_buffers(&self) {
        self.pool.lock().unwrap().clear();
    }

    /// Adapter name, e.g. `"Apple M2"`.
    pub fn adapter(&self) -> &str {
        &self.adapter
    }

    /// Backend of the adapter (`"metal"`, `"vulkan"`, `"dx12"`, `"browser-webgpu"`, ...).
    pub fn backend(&self) -> String {
        format!("{:?}", self.device.adapter_info().backend).to_lowercase()
    }

    /// The df64 self-test ([`df64`]), run once and cached. Blocking wrapper of
    /// [`Self::df64_check_async`] (native only).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn df64_check(&self) -> Df64Check {
        block_on(self.df64_check_async())
    }

    /// [`Self::df64_check`] as a future.
    pub async fn df64_check_async(&self) -> Df64Check {
        if let Some(c) = self.df64.lock().unwrap().clone() {
            return c;
        }
        let c = df64::check(&self.device, &self.queue).await;
        *self.df64.lock().unwrap() = Some(c.clone());
        c
    }

    /// Whether df64 passes its self-test on this device (native only; see [`Self::df64_check_async`]).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn df64_supported(&self) -> bool {
        matches!(self.df64_check(), Df64Check::Ok { .. })
    }

    /// Sets the arithmetic of the following calls ([`GpuPrecision`]; default
    /// [`GpuPrecision::Df64Full`]). A df64 mode first runs the self-test ([`Self::df64_check`]):
    /// if the device fails it, the setting is unchanged and the error is returned. Without a
    /// call, the default df64 falls back to $f\_{32}$ on such a device
    /// ([`Self::effective_precision`]). Blocking wrapper of [`Self::set_precision_async`] (native only).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn set_precision(&self, p: GpuPrecision) -> Result<(), GpuError> {
        block_on(self.set_precision_async(p))
    }

    /// [`Self::set_precision`] as a future.
    pub async fn set_precision_async(&self, p: GpuPrecision) -> Result<(), GpuError> {
        if p.is_df64()
            && let Df64Check::Failed(e) = self.df64_check_async().await
        {
            return Err(GpuError::Df64Unsupported(e));
        }
        self.precision.store(p.code(), Ordering::Relaxed);
        self.explicit.store(true, Ordering::Relaxed);
        Ok(())
    }

    /// The requested precision ([`Self::set_precision`], or the default).
    pub fn precision(&self) -> GpuPrecision {
        GpuPrecision::from_code(self.precision.load(Ordering::Relaxed))
    }

    /// Whether the precision was set with [`Self::set_precision`] (else it is the default).
    pub fn precision_is_explicit(&self) -> bool {
        self.explicit.load(Ordering::Relaxed)
    }

    /// The precision the kernels use and whether TwoProd uses `fma`: the requested one, or
    /// $f\_{32}$ when the default df64 fails the self-test on this device (an explicit df64 request
    /// was checked by [`Self::set_precision`]).
    pub async fn effective_precision_async(&self) -> (GpuPrecision, bool) {
        self.resolve(None).await
    }

    /// `p` (or the context's precision), with $f\_{32}$ if df64 fails the self-test, and the fma flag.
    async fn resolve(&self, p: Option<GpuPrecision>) -> (GpuPrecision, bool) {
        let p = p.unwrap_or_else(|| self.precision());
        if !p.is_df64() {
            return (p, true);
        }
        match self.df64_check_async().await {
            Df64Check::Ok { fma } => (p, fma),
            Df64Check::Failed(_) => (GpuPrecision::F32, true),
        }
    }

    /// Blocking [`Self::effective_precision_async`] (native only).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn effective_precision(&self) -> GpuPrecision {
        block_on(self.effective_precision_async()).0
    }

    /// A compute pipeline for entry point `entry` of WGSL `src`.
    fn compile(&self, label: &'static str, src: String, entries: &[&str]) -> Vec<wgpu::ComputePipeline> {
        let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(src.into()) });
        entries
            .iter()
            .map(|entry| {
                self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: None,
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
            .collect()
    }

    /// `phasor` and `max_rows` for `prec` ($f\_{32}$: compiled at creation).
    fn base_pipelines(&self, prec: GpuPrecision, fma: bool) -> [wgpu::ComputePipeline; 2] {
        if !prec.is_df64() {
            return [self.phasor.clone(), self.max_rows.clone()];
        }
        let key = (prec.code(), fma);
        let mut cache = self.df_base.lock().unwrap();
        if let Some((_, p)) = cache.iter().find(|(k, _)| *k == key) {
            return p.clone();
        }
        let v = self.compile("select_df64.wgsl", df_source(SHADER_DF, prec, fma), &["phasor", "max_rows"]);
        let p = [v[0].clone(), v[1].clone()];
        cache.push((key, p.clone()));
        p
    }

    /// `coarse_step` and `refine_select` for the window set of `lists` (side $2e + 1$), compiled
    /// with its atoms and IDW weights on first use and cached.
    fn set_pipelines(&self, lists: &Lists, e: usize, prec: GpuPrecision, fma: bool) -> [wgpu::ComputePipeline; 2] {
        let abl = self.abl();
        let key: Vec<i32> = [prec.code() as i32, fma as i32, e as i32, abl.0 as i32]
            .into_iter()
            .chain(lists.atom_start.iter().map(|&v| v as i32))
            .chain(lists.atoms.iter().copied())
            .chain(lists.idw.iter().map(|v| v.to_bits() as i32))
            .collect();
        let mut cache = self.set_gen.lock().unwrap();
        if let Some((_, p)) = cache.iter().find(|(k, _)| *k == key) {
            return p.clone();
        }
        let splice = |src: &str, begin: &str, end: &str, code: &str| {
            let (a, b) = (src.find(begin).unwrap(), src.find(end).unwrap());
            format!("{}{}{}", &src[..a], code, &src[b..])
        };
        if prec.is_df64() {
            let mut src = SHADER_DF.to_string();
            if !abl.off(GpuAblation::G23A) {
                src = splice(&src, "    // BEGIN atoms", "    // END atoms", &coarse_atoms_df(lists));
            }
            if !abl.off(GpuAblation::G23B) {
                src = splice(&src, "    // BEGIN idw", "    // END idw", &refine_idw_df(lists, e));
            }
            if abl.off(GpuAblation::G13) {
                src = ablation::direct_max(&src, true);
            }
            let v = self.compile("select_df64.wgsl (window set)", df_source(&src, prec, fma), &["coarse_step", "refine_select"]);
            let p = [v[0].clone(), v[1].clone()];
            cache.push((key, p.clone()));
            return p;
        }
        let mut src = SHADER.to_string();
        if !abl.off(GpuAblation::G23A) {
            src = splice(&src, "    // BEGIN atoms", "    // END atoms", &coarse_atoms(lists));
        }
        if !abl.off(GpuAblation::G23B) {
            src = splice(&src, "    // BEGIN idw", "    // END idw", &refine_idw(lists, e));
        }
        if abl.off(GpuAblation::G13) {
            src = ablation::direct_max(&src, false);
        }
        let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("select.wgsl (window set)"), source: wgpu::ShaderSource::Wgsl(src.into()) });
        let pipeline = |entry: &str| {
            self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let p = [pipeline("coarse_step"), pipeline("refine_select")];
        cache.push((key, p.clone()));
        p
    }

    /// The MMSE pipelines (`mmse`, `fringe_rows`) for revision side `k` (0: none) and the MMSE
    /// point lists `mlist` / `mstart`, compiled with `__KREV__` $= K$, the revision network
    /// ($K \le 5$) and the strips as constant offsets (`mmse_points`) on first use and cached.
    ///
    /// `cheb` is the degree of a Chebyshev noise table, `None` for PCHIP (`__CHEB__` / `__CHEBD__`).
    #[allow(clippy::too_many_arguments)]
    fn mmse_pipeline(&self, k: usize, mlist: &[i32], mstart: &[u32], m: usize, prec: GpuPrecision, fma: bool, cheb: Option<usize>) -> (wgpu::ComputePipeline, wgpu::ComputePipeline) {
        assert!(KREVS.contains(&k), "unsupported revision side");
        let abl = self.abl();
        let cheb_d = cheb.map_or(-1, |d| d as i32);
        let key: Vec<i32> = [prec.code() as i32, fma as i32, k as i32, cheb_d, mstart.len() as i32, abl.0 as i32].into_iter().chain(mstart.iter().map(|&v| v as i32)).chain(mlist.iter().copied()).collect();
        let mut cache = self.mmse.lock().unwrap();
        if let Some((_, p)) = cache.iter().find(|(kk, _)| *kk == key) {
            return p.clone();
        }
        if prec.is_df64() {
            // the generic strip loop (no `mmse_points`): see the module docs
            let mut src = cheb_source(MMSE_SHADER_DF, cheb).replace("__KREV__", &k.to_string()).replace("__NREV__", &(k * k).max(1).to_string());
            if (k == 3 || k == 5) && !abl.off(GpuAblation::G23C) {
                let (a, b) = (src.find("// BEGIN revise").unwrap(), src.find("// END revise").unwrap());
                src.replace_range(a..b, &revise_network_df(k, prec == GpuPrecision::Df64Full));
            }
            let v = self.compile("mmse_df64.wgsl", df_source(&src, prec, fma), &["mmse", "fringe_rows"]);
            let p = (v[0].clone(), v[1].clone());
            cache.push((key, p.clone()));
            return p;
        }
        let mut src = cheb_source(MMSE_SHADER, cheb).replace("__KREV__", &k.to_string()).replace("__NREV__", &(k * k).max(1).to_string());
        if (k == 3 || k == 5) && !abl.off(GpuAblation::G23C) {
            let (a, b) = (src.find("// BEGIN revise").unwrap(), src.find("// END revise").unwrap());
            src.replace_range(a..b, &revise_network(k));
        }
        let (a, b) = (src.find("    // BEGIN points").unwrap(), src.find("    // END points").unwrap());
        if let Some(code) = mmse_points(mlist, mstart, m).filter(|_| !abl.off(GpuAblation::G24A)) {
            src.replace_range(a..b, &code);
        }
        let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("mmse.wgsl"), source: wgpu::ShaderSource::Wgsl(src.into()) });
        let pipeline = |entry: &str| {
            self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let p = (pipeline("mmse"), pipeline("fringe_rows"));
        cache.push((key, p.clone()));
        p
    }

    /// Output rows per band so that every buffer of the band fits [`Self::max_buffer`]:
    /// $b\_z (h + 4e)\\,C \le L$ (input and phasor), $b\_c (h + 2e)(C - 2e) \le L$ (coarse map) and
    /// $b\_o\\, h\\, (C - 2e) \le L$ (output), with the record sizes $b$ of the requested precision
    /// ($f\_{32}$: 8, 16, 16; df64: 16, 24, 32).
    fn band_rows(&self, cols: usize, out_c: usize, e: usize, prec: Option<GpuPrecision>) -> usize {
        let sz = Sizes::of(prec.unwrap_or_else(|| self.precision()).is_df64());
        let l = self.max_buffer as usize;
        let by_in = (l / (sz.z as usize * cols.max(1))).saturating_sub(4 * e);
        let by_coarse = (l / (sz.coarse as usize * out_c.max(1))).saturating_sub(2 * e);
        let by_out = l / (sz.out as usize * out_c.max(1));
        by_in.min(by_coarse).min(by_out).max(1)
    }
}

/// WGSL of the coarse step's atom sums for one window set, replacing the generic loop over
/// `atom_start` / `atoms`: each atom $A\_m$ ($m$ = membership bits: sectors 0..3, bit 4 $\Omega$) is
/// summed point by point with its offsets as constants, then added to its windows, in increasing
/// $m$, so the sums are those of the generic loop (no per-point loads of the offset lists).
fn coarse_atoms(lists: &Lists) -> String {
    use std::fmt::Write;
    let mut w = String::from("    // generated by gpu::coarse_atoms\n");
    for m in 1..ATOM_MASKS {
        let (a0, a1) = (lists.atom_start[m] as usize, lists.atom_start[m + 1] as usize);
        if a0 == a1 {
            continue;
        }
        w.push_str("    {\n        var acc = vec2<f32>(0.0, 0.0);\n");
        for k in a0..a1 {
            let _ = writeln!(w, "        acc = acc + u[u32(base + ({}) * w + ({}))];", lists.atoms[2 * k + 1], lists.atoms[2 * k]);
        }
        let n = a1 - a0;
        for s in 0..4 {
            if (m >> s) & 1 == 1 {
                let _ = writeln!(w, "        s{s} = s{s} + acc;\n        n{s} = n{s} + {n}u;");
            }
        }
        if m & 16 != 0 {
            w.push_str("        ao = ao + acc;\n");
        }
        w.push_str("    }\n");
    }
    w
}

/// WGSL of the IDW sums $W\_s$ of `refine_select` for one window set: for centres whose whole
/// $(2e + 1)^2$ neighbourhood is on the map (all but a border of $e$), the neighbours are unrolled
/// with their offsets and weights $T\_{idw}(r^2)$ as constants (bit-exact `bitcast` literals; the
/// centre, $T\_{idw}(0) = 0$, is skipped), in the loop's row-major order, so $W\_s$ is unchanged.
/// Border centres keep the generic loop (valid neighbours only).
fn refine_idw(lists: &Lists, e: usize) -> String {
    use std::fmt::Write;
    let (generic_a, generic_b) = (SHADER.find("    // BEGIN idw").unwrap(), SHADER.find("    // END idw").unwrap());
    let generic = &SHADER[generic_a..generic_b];
    let generic = &generic[generic.find('\n').unwrap() + 1..]; // without the BEGIN line
    let mut w = String::from("    // generated by gpu::refine_idw\n");
    let _ = writeln!(w, "    if (rc >= {e}u && rc + {e}u < P.coarse_rows && c >= {e}u && c + {e}u < P.out_c) {{");
    let _ = writeln!(w, "        let b0 = (rc - {e}u) * P.out_c + c - {e}u;");
    let e = e as i32;
    for dy in -e..=e {
        for dx in -e..=e {
            let t = lists.idw[(dx * dx + dy * dy) as usize];
            if t == 0.0 {
                continue;
            }
            let _ = writeln!(
                w,
                "        {{ let n = coarse[b0 + {}u * P.out_c + {}u]; ws[n.sector] = ws[n.sector] + bitcast<f32>({}u) * select(0.0, n.mag, n.mag > thr); }}",
                dy + e,
                dx + e,
                t.to_bits()
            );
        }
    }
    w.push_str("    } else {\n");
    for line in generic.lines() {
        let _ = writeln!(w, "    {line}");
    }
    w.push_str("    }\n");
    w
}

/// WGSL of the MMSE window loop for one set of point lists (`mlist`: $\Omega$'s points, then strip
/// $q$ of candidate width $i$ at `mstart[i m + q] .. mstart[i m + q + 1]`), with constant offsets
/// instead of loads from `mlist`. `None` keeps the generic loop.
///
/// * **One width** ($m$ strips): a `switch` over the strip's start `first`, each case the strip's
///   points in list order, so the sums are those of the loop. 2048², fixed $w = 3$: `mmse`
///   4.21 → 3.53 ms on synthetic fringes; end to end 44.6 → 35.5 ms on a real Sentinel-1 crop.
/// * **Several widths** (strip rule, the adaptive default): `None`, the generic loop. Neighbouring
///   centres of a real interferogram pick different windows and widths, and a GPU runs divergent
///   `switch` cases one after the other. Two generated variants were measured and dropped:
///   - one case per strip of every width: `mmse` 4.97 → 6.42 ms on synthetic fringes;
///   - a `switch` over $q$ adding the nested strips level by level (`if (wi >= l)`): 4.97 →
///     4.20 ms on synthetic fringes, where neighbours agree, but on real data the whole call took
///     2.1–2.5× as long as with the loop (2048² crops of swiss_alps / Sentinel-1: 49.2 / 44.6 ms
///     vs 21.5 / 21.1 ms; the full 96 Mpx swiss_alps: 1141 vs 448 ms).
fn mmse_points(mlist: &[i32], mstart: &[u32], m: usize) -> Option<String> {
    use std::fmt::Write;
    if (mstart.len() - 1) / m != 1 {
        return None;
    }
    let pt = |k: usize| format!("acc_point(&ac, u[u32(base + ({}) * w + ({}))], A, alpha, lo, hi);", mlist[2 * k + 1], mlist[2 * k]);
    let mut w = String::from("    // generated by gpu::mmse_points\n    _ = arrayLength(&mlist); // keeps `mlist` in the derived layout (bound by the host)\n");
    w.push_str("    switch first {\n");
    let starts = std::iter::once(0u32).chain(mstart.iter().copied()).collect::<Vec<_>>();
    for pair in starts.windows(2) {
        let (a, b) = (pair[0] as usize, pair[1] as usize);
        if a == b {
            continue;
        }
        let _ = writeln!(w, "        case {a}u: {{");
        for k in a..b {
            let _ = writeln!(w, "            {}", pt(k));
        }
        w.push_str("        }\n");
    }
    w.push_str("        default: {}\n    }\n");
    Some(w)
}

/// WGSL of the centre revision for side $K$ as straight-line code: the $n = K^2$ wrapped
/// differences in named variables, the singularity test, then the sorting network of the CPU's
/// [`Network`](crate::model::lee::revise::Network) sorter ([`network`](crate::model::lee::revise::network))
/// as `min` / `max` pairs and the trimmed sum in sorted order (as on the CPU). Named variables stay
/// in registers; the generic version's `array<f32, n>` indexed by loop counters did not (2.6 of
/// the 6.4 ms of the `mmse` pass at 2048², $K = 3$).
fn revise_network(k: usize) -> String {
    use std::fmt::Write;
    let (n, r) = (k * k, (k / 2) as i32);
    let mut w = String::from("// Revised centre relative to the observed one (generated by gpu::revise_network for K = ");
    let _ = writeln!(w, "{k}): trimmed mean of the K x K wrapped differences if the centre is singular, else 0.");
    w.push_str("fn revise(base: i32, w: i32, uc: vec2<f32>) -> f32 {\n");
    for (i, (dy, dx)) in (-r..=r).flat_map(|dy| (-r..=r).map(move |dx| (dy, dx))).enumerate() {
        if dy == 0 && dx == 0 {
            let _ = writeln!(w, "    var v{i} = 0.0; // the centre: exactly 0, as on the CPU");
        } else {
            let _ = writeln!(w, "    var v{i} = rel(u[u32(base + ({dy}) * w + ({dx}))], uc);");
        }
    }
    let count = |op: &str| (0..n).map(|i| format!("select(0u, 1u, v{i} {op} 0.0)")).collect::<Vec<_>>().join(" + ");
    let _ = writeln!(w, "    let le = {};", count("<="));
    let _ = writeln!(w, "    let ge = {};", count(">="));
    w.push_str("    let t = M.trim;\n    if (le > t && ge > t) {\n        return 0.0;\n    }\n");
    let (cs, len) = crate::model::lee::revise::network(n);
    for &(a, b) in &cs[..len] {
        let _ = writeln!(w, "    {{ let a = min(v{a}, v{b}); v{b} = max(v{a}, v{b}); v{a} = a; }}");
    }
    w.push_str("    var sum = 0.0;\n");
    for i in 0..n {
        let _ = writeln!(w, "    sum = sum + select(0.0, v{i}, {i}u >= t && {i}u < {n}u - t);");
    }
    let _ = writeln!(w, "    return sum / f32({n}u - 2u * t);\n}}");
    w
}

/// A df64 shader: the library ([`df64::library`], `fma` for TwoProd) followed by `src` with
/// `__FULL__` set for `prec`.
/// The MMSE source with the noise-table constants: `CHEB` and its degree `CHEB_D` (1 for PCHIP,
/// where the Chebyshev code is dead).
fn cheb_source(src: &str, cheb: Option<usize>) -> String {
    src.replace("__CHEBD__", &cheb.unwrap_or(1).to_string()).replace("__CHEB__", if cheb.is_some() { "true" } else { "false" })
}

/// The noise table as `table` of the MMSE shaders reads it, with its `MParams` fields:
/// `(rho_max, scale, extra, nodes, nint, data, degree)`, `rho_max` and `scale` as (hi, lo) pairs.
///
/// Chebyshev ([`NoiseTable::stats`](crate::noise::NoiseTable::stats)): `nodes` cells of the index
/// (the interval of each), $(\frac{a + b}{2}, \frac{2}{b - a})$ per interval, then per interval the
/// monomial coefficients (in $u$) of $g$ and of $r$, the latter divided by $\xi$ for a normalised table;
/// `scale` $=$ cells$/\varphi\_{max}$. PCHIP: `NoiseTable::gpu_data`. In df64 every value is a pair.
#[allow(clippy::type_complexity)]
fn noise_table_data(table: &crate::noise::NoiseTable, df: bool) -> ([f32; 2], [f32; 2], f32, u32, u32, Vec<f32>, Option<usize>) {
    let push = |v: &mut Vec<f32>, x: f64| {
        if df {
            v.extend(df64::split(x));
        } else {
            v.push(x as f32);
        }
    };
    let pair = |x: f64| if df { df64::split(x) } else { [x as f32, 0.0] };
    if let Some(c) = table.cheb() {
        let mut v = Vec::new();
        for &j in &c.cell {
            push(&mut v, j as f64);
        }
        for &(m, s) in &c.map {
            push(&mut v, m);
            push(&mut v, s);
        }
        let rs = if table.normalized() { 1.0 / table.xi() } else { 1.0 };
        for (i, &x) in c.p.iter().enumerate() {
            // function index (0: g, 1: r) of coefficient i
            push(&mut v, if (i / (c.d + 1)) % c.k == 1 { x * rs } else { x });
        }
        let fine = c.fine();
        return (pair(table.rho_max()), pair(fine as f64 / c.x_max), 0.0, fine as u32, c.intervals() as u32, v, Some(c.d));
    }
    let (rho_max, scale, extra, data) = if df { table.gpu_data_df64() } else { table.gpu_data() }.expect("a PCHIP table");
    // f32: 4 arrays of `nodes`; df64: 4 arrays of `nodes` (hi, lo) pairs
    let nodes = (data.len() / if df { 8 } else { 4 }) as u32;
    (rho_max, scale, extra, nodes, 0, data, None)
}

fn df_source(src: &str, prec: GpuPrecision, fma: bool) -> String {
    let full = if prec == GpuPrecision::Df64Full { "true" } else { "false" };
    format!("{}\n{}", df64::library(fma), src.replace("__FULL__", full))
}

/// [`coarse_atoms`] for `select_df64.wgsl`: the same sums in the same order, as df64 complex
/// additions.
fn coarse_atoms_df(lists: &Lists) -> String {
    use std::fmt::Write;
    let mut w = String::from("    // generated by gpu::coarse_atoms_df\n");
    for m in 1..ATOM_MASKS {
        let (a0, a1) = (lists.atom_start[m] as usize, lists.atom_start[m + 1] as usize);
        if a0 == a1 {
            continue;
        }
        let _ = writeln!(w, "    {{\n        var acc = u[u32(base + ({}) * w + ({}))];", lists.atoms[2 * a0 + 1], lists.atoms[2 * a0]);
        for k in a0 + 1..a1 {
            let _ = writeln!(w, "        acc = c_add(acc, u[u32(base + ({}) * w + ({}))]);", lists.atoms[2 * k + 1], lists.atoms[2 * k]);
        }
        let n = a1 - a0;
        for s in 0..4 {
            if (m >> s) & 1 == 1 {
                let _ = writeln!(w, "        s{s} = c_add(s{s}, acc);\n        n{s} = n{s} + {n}u;");
            }
        }
        if m & 16 != 0 {
            w.push_str("        ao = c_add(ao, acc);\n");
        }
        w.push_str("    }\n");
    }
    w
}

/// [`refine_idw`] for `select_df64.wgsl`: interior centres unrolled with the weights
/// $T\_{idw}(r^2)$ as df64 literals ([`df64::split`] of the $f\_{64}$ table), in the loop's order;
/// `vote` adds in df64 (`Df64Full`) or $f\_{32}$ (`Df64Sums`).
fn refine_idw_df(lists: &Lists, e: usize) -> String {
    use std::fmt::Write;
    let (generic_a, generic_b) = (SHADER_DF.find("    // BEGIN idw").unwrap(), SHADER_DF.find("    // END idw").unwrap());
    let generic = &SHADER_DF[generic_a..generic_b];
    let generic = &generic[generic.find('\n').unwrap() + 1..];
    let mut w = String::from("    // generated by gpu::refine_idw_df\n");
    let _ = writeln!(w, "    if (rc >= {e}u && rc + {e}u < P.coarse_rows && c >= {e}u && c + {e}u < P.out_c) {{");
    let _ = writeln!(w, "        let b0 = (rc - {e}u) * P.out_c + c - {e}u;");
    let e = e as i32;
    for dy in -e..=e {
        for dx in -e..=e {
            let t = lists.idw64[(dx * dx + dy * dy) as usize];
            if t == 0.0 {
                continue;
            }
            let [h, l] = df64::split(t);
            let _ = writeln!(w, "        vote(&ws, coarse[b0 + {}u * P.out_c + {}u], vec2<f32>({}, {}), thr);", dy + e, dx + e, df64::lit(h), df64::lit(l));
        }
    }
    w.push_str("    } else {\n");
    for line in generic.lines() {
        let _ = writeln!(w, "    {line}");
    }
    w.push_str("    }\n");
    w
}

/// [`revise_network`] for `mmse_df64.wgsl`: the $K^2$ differences $d\_k = \operatorname{wrap}(\psi\_k - \psi\_c)$
/// (`full`: df64; else $f\_{32}$ from the hi parts) in named variables, the singularity test, the
/// CPU's comparator network and the trimmed sum in sorted order; returns $\tilde\psi\_c$
/// (absolute, $(-\pi, \pi]$).
fn revise_network_df(k: usize, full: bool) -> String {
    use std::fmt::Write;
    let (n, r) = (k * k, (k / 2) as i32);
    let mut w = String::from("// Revised centre (generated by gpu::revise_network_df for K = ");
    let _ = writeln!(w, "{k}): psi_c + the trimmed mean of the K x K wrapped differences if the centre is singular, else psi_c.");
    w.push_str("fn revise(base: i32, w: i32, pc: vec2<f32>) -> vec2<f32> {\n");
    for (i, (dy, dx)) in (-r..=r).flat_map(|dy| (-r..=r).map(move |dx| (dy, dx))).enumerate() {
        let zero = if full { "vec2<f32>(0.0, 0.0)" } else { "0.0" };
        if dy == 0 && dx == 0 {
            let _ = writeln!(w, "    var v{i} = {zero}; // the centre: exactly 0");
        } else if full {
            let _ = writeln!(w, "    var v{i} = df_wrap(df_sub(psi[u32(base + ({dy}) * w + ({dx}))], pc));");
        } else {
            let _ = writeln!(w, "    var v{i} = wrap(psi[u32(base + ({dy}) * w + ({dx}))].x - pc.x);");
        }
    }
    let x = if full { ".x" } else { "" };
    let count = |op: &str| (0..n).map(|i| format!("select(0u, 1u, v{i}{x} {op} 0.0)")).collect::<Vec<_>>().join(" + ");
    let _ = writeln!(w, "    let le = {};", count("<="));
    let _ = writeln!(w, "    let ge = {};", count(">="));
    w.push_str("    let t = M.trim;\n    if (le > t && ge > t) {\n        return pc;\n    }\n");
    let (cs, len) = crate::model::lee::revise::network(n);
    for &(a, b) in &cs[..len] {
        if full {
            let _ = writeln!(w, "    {{ let a = df_min(v{a}, v{b}); v{b} = df_max(v{a}, v{b}); v{a} = a; }}");
        } else {
            let _ = writeln!(w, "    {{ let a = min(v{a}, v{b}); v{b} = max(v{a}, v{b}); v{a} = a; }}");
        }
    }
    if full {
        w.push_str("    var sum = vec2<f32>(0.0, 0.0);\n");
        for i in 0..n {
            let _ = writeln!(w, "    if ({i}u >= t && {i}u < {n}u - t) {{ sum = df_add(sum, v{i}); }}");
        }
    } else {
        w.push_str("    var sum = 0.0;\n");
        for i in 0..n {
            let _ = writeln!(w, "    sum = sum + select(0.0, v{i}, {i}u >= t && {i}u < {n}u - t);");
        }
        w.push_str("    let sumd = df(sum);\n");
    }
    let sum = if full { "sum" } else { "sumd" };
    let _ = writeln!(w, "    return df_wrap_half_open(df_add(pc, df_div_f({sum}, f32({n}u - 2u * t))));\n}}");
    w
}

/// Offset lists of one window set, expanded on the host in the CPU's order.
struct Lists {
    atoms: Vec<i32>,      // the union of sectors and Omega as pairs (dx, dy), grouped by atom
    atom_start: Vec<u32>, // ATOM_MASKS + 1 starts (in pairs)
    fine: Vec<i32>,       // all m strips, pairs
    fine_start: Vec<u32>, // m + 1 prefix offsets (in pairs)
    centre: [u32; 4],     // q0(s)
    idw: Vec<f32>,        // T_idw[r^2], T_idw[0] = 0
    idw64: Vec<f64>,      // the same in f64 (df64 kernels)
    e2: [f32; 8],
    e2_64: [f64; 8],      // the same in f64         // e^{j k gamma_s}, s = 0..4, as (re, im) pairs (k = 1 literal, 2 doubled)
    literal: u32,         // 1: literal eq. 9, 0: doubled angle
}

impl Lists {
    fn new<W: WindowSet>(mask: &W) -> Self {
        // the selection record packs window indices (up to the omni index m) into one byte each
        assert!(mask.num_windows() < 256, "the GPU kernel supports at most 255 directional windows");
        let (mut atoms, mut atom_start) = (Vec::new(), vec![0u32, 0]);
        let at = mask.atoms();
        for m in 1..ATOM_MASKS {
            at.iter_atom(m, |dx, dy| atoms.extend([dx, dy]));
            atom_start.push((atoms.len() / 2) as u32);
        }
        let (mut fine, mut fine_start) = (Vec::new(), vec![0u32]);
        for q in 0..mask.num_windows() {
            mask.iter_win(q, |dx, dy| fine.extend([dx, dy]));
            fine_start.push((fine.len() / 2) as u32);
        }
        let centre = std::array::from_fn(|s| mask.pre_window(s) as u32);
        let idw64: Vec<f64> = mask.idw_table().to_vec();
        let idw = idw64.iter().map(|&v| v as f32).collect();
        let mode = mask.idw_angle();
        let p = mask.sector_phasors(mode);
        let e2_64: [f64; 8] = std::array::from_fn(|k| if k % 2 == 0 { p[k / 2].re } else { p[k / 2].im });
        let e2 = e2_64.map(|v| v as f32);
        Self { atoms, atom_start, fine, fine_start, centre, idw, idw64, e2, e2_64, literal: (mode == IdwAngle::Literal) as u32 }
    }
}

/// $z$ as interleaved $f\_{32}$ pairs. `Complex<f32>` is `#[repr(C)]` `{re, im}`, so it is
/// reinterpreted without a copy; other `T` are converted in parallel.
fn as_f32_pairs<T: Float + Send + Sync + 'static>(arr: &[Complex<T>]) -> std::borrow::Cow<'_, [u8]> {
    if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>() {
        // SAFETY: T = f32 and `Complex<f32>` is `#[repr(C)]` with two f32 fields.
        let bytes = unsafe { std::slice::from_raw_parts(arr.as_ptr() as *const u8, std::mem::size_of_val(arr)) };
        return std::borrow::Cow::Borrowed(bytes);
    }
    let v: Vec<u8> = arr
        .par_iter()
        .flat_map_iter(|z| {
            let (re, im) = (z.re.to_f32().unwrap_or(f32::NAN), z.im.to_f32().unwrap_or(f32::NAN));
            re.to_ne_bytes().into_iter().chain(im.to_ne_bytes())
        })
        .collect();
    std::borrow::Cow::Owned(v)
}

/// $z$ as df64 complex numbers, $(\Re z\_h, \Im z\_h, \Re z\_l, \Im z\_l) \in f\_{32}^4$ ([`df64::split`];
/// $l = 0$ for $f\_{32}$ input, which is exact).
fn as_df_quads<T: Float + Send + Sync + 'static>(arr: &[Complex<T>]) -> std::borrow::Cow<'_, [u8]> {
    let v: Vec<u8> = arr
        .par_iter()
        .flat_map_iter(|z| {
            let ([rh, rl], [ih, il]) = (df64::split(z.re.to_f64().unwrap_or(f64::NAN)), df64::split(z.im.to_f64().unwrap_or(f64::NAN)));
            [rh, ih, rl, il].into_iter().flat_map(f32::to_ne_bytes)
        })
        .collect();
    std::borrow::Cow::Owned(v)
}

/// [`sar_filter`](crate::sar_filter) on the GPU with the native kernel: same input, output
/// layout and algorithm, in the context's precision ([`Gpu::set_precision`]; default df64,
/// see the [module docs](self#precision)).
#[cfg(not(target_arch = "wasm32"))]
pub fn sar_filter_gpu<T, W: WindowSet>(
    window: &W,
    arr: &[Complex<T>],
    rows: usize,
    cols: usize,
    gpu: &Gpu,
) -> Array2<Selected>
where
    T: Float + Send + Sync + 'static,
{
    sar_filter_gpu_cancellable(window, arr, rows, cols, gpu, &AtomicBool::new(false)).unwrap()
}

/// [`sar_filter_gpu`] that stops with [`Cancelled`] once `cancel` is set (checked between bands;
/// a running band finishes).
#[cfg(not(target_arch = "wasm32"))]
pub fn sar_filter_gpu_cancellable<T, W: WindowSet>(
    window: &W,
    arr: &[Complex<T>],
    rows: usize,
    cols: usize,
    gpu: &Gpu,
    cancel: &AtomicBool,
) -> Result<Array2<Selected>, Cancelled>
where
    T: Float + Send + Sync + 'static,
{
    let band = gpu.band_rows(cols, W::interior(rows, cols).1, W::SIDE / 2, None);
    block_on(run(window, arr, rows, cols, gpu, band, None, cancel))
}

/// [`sar_filter_gpu_cancellable`] in `precision` instead of the context's
/// ([`Gpu::set_precision`]; `None`: the context's), for callers that share one [`Gpu`] between
/// threads. A df64 mode on a device that fails the self-test runs in $f\_{32}$.
#[cfg(not(target_arch = "wasm32"))]
pub fn sar_filter_gpu_with_precision<T, W: WindowSet>(
    window: &W,
    arr: &[Complex<T>],
    rows: usize,
    cols: usize,
    gpu: &Gpu,
    precision: Option<GpuPrecision>,
    cancel: &AtomicBool,
) -> Result<Array2<Selected>, Cancelled>
where
    T: Float + Send + Sync + 'static,
{
    let band = gpu.band_rows(cols, W::interior(rows, cols).1, W::SIDE / 2, precision);
    block_on(run(window, arr, rows, cols, gpu, band, precision, cancel))
}

/// [`sar_filter_gpu`] as a future (the WebGPU entry point; natively the same work).
pub async fn sar_filter_gpu_async<T, W: WindowSet>(window: &W, arr: &[Complex<T>], rows: usize, cols: usize, gpu: &Gpu) -> Array2<Selected>
where
    T: Float + Send + Sync + 'static,
{
    let band = gpu.band_rows(cols, W::interior(rows, cols).1, W::SIDE / 2, None);
    run(window, arr, rows, cols, gpu, band, None, &AtomicBool::new(false)).await.unwrap()
}

/// The kernel with an explicit band height (`band` output rows per dispatch).
async fn run<T, W: WindowSet>(
    window: &W,
    arr: &[Complex<T>],
    rows: usize,
    cols: usize,
    gpu: &Gpu,
    band: usize,
    prec: Option<GpuPrecision>,
    cancel: &AtomicBool,
) -> Result<Array2<Selected>, Cancelled>
where
    T: Float + Send + Sync + 'static,
{
    let (out_r, out_c) = W::interior(rows, cols);
    let mut out = Vec::with_capacity(out_r * out_c);
    let (prec, fma) = gpu.resolve(prec).await;
    let df = prec.is_df64();
    bands(window, arr, rows, cols, gpu, band, None, (prec, fma), cancel, |view| {
        out.par_extend(view.par_chunks_exact(Sizes::of(df).out as usize).map(|b| {
            let w = |k: usize| u32::from_ne_bytes(b[4 * k..4 * k + 4].try_into().unwrap());
            let f32_at = |k: usize| f32::from_bits(w(k));
            // f32: words 1..3; df64: (hi, lo) pairs at words 2, 4, 6
            let f = |k: usize| if df { df64::join(f32_at(2 * k), f32_at(2 * k + 1)) } else { f32_at(k) as f64 };
            let ix = |k: u32| ((w(0) >> (8 * k)) & 0xff) as usize;
            Selected {
                coarse: Narrowed { sector: ix(0), window: ix(1), magnitude: f(1), omni_h2: f(2) },
                window: ix(2),
                magnitude: f(3),
                refined: ix(3),
            }
        }))
    })
    .await?;
    Ok(Array2::from_shape_vec((out_r, out_c), out).unwrap())
}

/// Host data of the MMSE pass ([`lee2020_filter_gpu`]).
struct MmseHost<'a> {
    pipeline: wgpu::ComputePipeline,
    /// `fringe_rows`, dispatched before `mmse` when the strip rule reads $\hat k$.
    fringe: Option<wgpu::ComputePipeline>,
    _gpu: std::marker::PhantomData<&'a Gpu>,
    mparams: Vec<u8>,
    /// $\Omega$'s points, then every candidate strip (pairs).
    mlist: Vec<i32>,
    /// Starts of the strips in `mlist` (in pairs), $n\_w m + 1$ entries.
    mstart: Vec<u32>,
    /// Noise table, then the strip rule (edges and cells as $f\_{32}$).
    table: Vec<f32>,
    /// $\vert\rho\vert$ raster in $f\_{32}$, $R \times C$.
    coherence: Option<Vec<f32>>,
    /// Output planes per centre: 1 (phase) or 4 (phase, $b$, $\vert\rho\vert$, count | width index).
    planes: u32,
}

/// The band loop shared by [`run`] and [`run_filter`]: uploads, the passes `phasor`,
/// `coarse_step`, `refine_select` (and `mmse` when `mmse` is given) per band, and one readback
/// per band of the last pass's records, handed to `sink` in row-major order.
#[allow(clippy::too_many_arguments)]
async fn bands<T, W: WindowSet>(
    window: &W,
    arr: &[Complex<T>],
    rows: usize,
    cols: usize,
    gpu: &Gpu,
    band: usize,
    mmse: Option<&MmseHost<'_>>,
    (prec, fma): (GpuPrecision, bool),
    cancel: &AtomicBool,
    mut sink: impl FnMut(&[u8]),
) -> Result<(), Cancelled>
where
    T: Float + Send + Sync + 'static,
{
    assert_eq!(arr.len(), rows * cols, "Array dimensions do not match input lenght");
    let e = W::SIDE / 2;
    let (out_r, out_c) = W::interior(rows, cols);
    if out_r * out_c == 0 {
        return Ok(());
    }
    #[cfg(feature = "progress")]
    let (mut tm, t_all) = ([std::time::Duration::ZERO; 5], std::time::Instant::now());
    #[cfg(feature = "progress")]
    let t = std::time::Instant::now();
    let (dev, lists) = (&gpu.device, Lists::new(window));
    let df = prec.is_df64();
    let sz = Sizes::of(df);
    let z = if df { as_df_quads(arr) } else { as_f32_pairs(arr) };
    let storage = |label, data: &[u8]| {
        dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: data, usage: wgpu::BufferUsages::STORAGE })
    };
    let bytes = |v: &[u32]| v.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>();
    let words = |v: &[i32]| v.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>();
    let floats = |v: &[f32]| v.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>();
    let [coarse_p, select_p] = gpu.set_pipelines(&lists, e, prec, fma);
    let [phasor_p, max_p] = gpu.base_pipelines(prec, fma);
    let fine = storage("fine", &words(&lists.fine));
    let fine_start = storage("fine_start", &bytes(&lists.fine_start));
    let idw = if df {
        storage("idw", &floats(&lists.idw64.iter().flat_map(|&v| df64::split(v)).collect::<Vec<f32>>()))
    } else {
        storage("idw", &floats(&lists.idw))
    };
    // MMSE: settings, Omega's list and the noise table, uploaded once
    let mm = mmse.map(|m| {
        let mp = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("mparams"), contents: &m.mparams, usage: wgpu::BufferUsages::UNIFORM });
        (mp, storage("mlist", &words(&m.mlist)), storage("table", &floats(&m.table)), storage("mstart", &bytes(&m.mstart)))
    });
    let rec: u64 = mmse.map_or(sz.out, |m| 4 * m.planes as u64);
    #[cfg(feature = "progress")]
    { tm[0] += t.elapsed(); }

    let mut pending: Option<Pending> = None;
    // full filter: bands of about OVERLAP_ROWS rows (at most `band`, the buffer limit), split
    // evenly, so that with two in flight one band's upload / readback overlaps the other's passes.
    // The selection alone keeps the largest bands: its time is the host's widening into
    // `Selected`, and splitting it made it slower (2048², 27.3 → 29.5 ms).
    let abl = gpu.abl();
    let target = if mmse.is_some() && !abl.off(GpuAblation::G24B) { OVERLAP_ROWS } else { usize::MAX };
    let n_bands = out_r.div_ceil(band.max(1)).max(out_r.div_ceil(target));
    let band = out_r.div_ceil(n_bands);
    for r0 in (0..out_r).step_by(band.max(1)) {
        if cancel.load(Ordering::Relaxed) {
            return Err(Cancelled);
        }
        // Output rows [r0, r0 + h) need the coarse map rows [cr0, cr1) (halo e, clipped to the
        // map: the valid-neighbours rule), which need the input rows [cr0, cr1 + 2e).
        #[cfg(feature = "progress")]
        let t = std::time::Instant::now();
        let h = band.min(out_r - r0);
        let (cr0, cr1) = (r0.saturating_sub(e), (r0 + h + e).min(out_r));
        let coarse_rows = cr1 - cr0;
        let in_rows = coarse_rows + 2 * e;
        let n_in = in_rows * cols;
        let zpx = sz.z as usize;
        let z_band = &z[zpx * cr0 * cols..zpx * (cr0 * cols + n_in)];

        let mut params = bytes(&[
            in_rows as u32, cols as u32, out_c as u32, h as u32,
            e as u32, n_in as u32, coarse_rows as u32, (r0 - cr0) as u32,
            lists.centre[0], lists.centre[1], lists.centre[2], lists.centre[3],
        ]);
        params.extend(floats(&lists.e2));
        // literal flag + padding: a uniform struct is a multiple of 16 bytes
        params.extend(bytes(&[lists.literal, 0, 0, 0]));
        if df {
            // lo parts of e^{j k gamma_s} (the hi parts are `e2a` / `e2b`)
            params.extend(floats(&lists.e2_64.map(|v| df64::split(v)[1])));
        }
        let params = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("params"),
            contents: &params,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        use wgpu::BufferUsages as U;
        // pooled per-band buffers (possibly larger than needed: bound with their exact sizes)
        let z_size = z_band.len() as u64;
        let zb = gpu.take("z", z_size, U::STORAGE | U::COPY_DST);
        gpu.queue.write_buffer(&zb, 0, z_band);
        let u_size = sz.u * n_in as u64;
        // ablation G3: phasors (and df64 phases) computed on the host and uploaded
        let host_u = if abl.off(GpuAblation::G3) { U::COPY_DST } else { U::empty() };
        let u = gpu.take("u", u_size, U::STORAGE | host_u);
        // df64: the phases psi = arg z (8-byte dummy, unbound, in f32)
        let psi_size = if df { sz.psi * n_in as u64 } else { 8 };
        let psib = gpu.take("psi", psi_size, U::STORAGE | host_u);
        if abl.off(GpuAblation::G3) {
            let (hu, hpsi) = ablation::host_phasors(&arr[cr0 * cols..cr0 * cols + n_in], df);
            gpu.queue.write_buffer(&u, 0, &hu);
            if df {
                gpu.queue.write_buffer(&psib, 0, &hpsi);
            }
        }
        let cb_size = sz.coarse * (coarse_rows * out_c) as u64;
        // ablation G16: the coarse map goes to the host and back
        let round_trip = if abl.off(GpuAblation::G16) { U::COPY_SRC | U::COPY_DST } else { U::empty() };
        let cb = gpu.take("coarse", cb_size, U::STORAGE | round_trip);
        let ob_size = sz.out * (h * out_c) as u64;
        let ob = gpu.take("out", ob_size, U::STORAGE | U::COPY_SRC);
        let out_size = rec * (h * out_c) as u64;
        let staging = gpu.take("staging", out_size, U::MAP_READ | U::COPY_DST);
        let sized = |b: &wgpu::Buffer, n: u64| (b.clone(), Some(n));
        let (zb, u, cb, ob, psi) = (sized(&zb, z_size), sized(&u, u_size), sized(&cb, cb_size), sized(&ob, ob_size), sized(&psib, psi_size));
        let whole = |b: &wgpu::Buffer| (b.clone(), None);
        let (params, fine, fine_start, idw) = (whole(&params), whole(&fine), whole(&fine_start), whole(&idw));

        let bind = |p: &wgpu::ComputePipeline, entries: &[(u32, &(wgpu::Buffer, Option<u64>))]| {
            let entries: Vec<_> = entries
                .iter()
                .map(|(b, (buf, n))| wgpu::BindGroupEntry {
                    binding: *b,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: buf, offset: 0, size: n.and_then(wgpu::BufferSize::new) }),
                })
                .collect();
            dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &p.get_bind_group_layout(0), entries: &entries })
        };
        let bg_phasor = if df { bind(&phasor_p, &[(0, &params), (1, &zb), (2, &u), (17, &psi)]) } else { bind(&phasor_p, &[(0, &params), (1, &zb), (2, &u)]) };
        // ablation G23a: the generic atom loop reads the atom lists (the generated sums do not)
        let atom_bufs = abl.off(GpuAblation::G23A).then(|| (whole(&storage("atoms", &words(&lists.atoms))), whole(&storage("atom_start", &bytes(&lists.atom_start)))));
        let bg_coarse = match &atom_bufs {
            Some((a, s)) => bind(&coarse_p, &[(0, &params), (2, &u), (3, a), (7, s), (8, &cb)]),
            None => bind(&coarse_p, &[(0, &params), (2, &u), (8, &cb)]),
        };
        let rm_size = sz.rmax * (coarse_rows * out_c) as u64;
        let rmb = gpu.take("rmax", rm_size, U::STORAGE);
        let rm = sized(&rmb, rm_size);
        let bg_max = bind(&max_p, &[(0, &params), (8, &cb), (10, &rm)]);
        let bg_select = bind(&select_p, &[(0, &params), (2, &u), (4, &fine), (5, &fine_start), (6, &ob), (8, &cb), (9, &idw), (10, &rm)]);
        // the MMSE pass: coherence rows of the band (4-byte dummy without a raster) and the output
        let mmse_pass = mmse.zip(mm.as_ref()).map(|(m, (mp, mlist, table, mstart))| {
            // coherence: f32 (df64: hi, lo pairs) per pixel
            let cw = if df { 2 } else { 1 };
            let coh_size = if m.coherence.is_some() { 4 * cw as u64 * n_in as u64 } else { 8 };
            let coh = gpu.take("coherence", coh_size, U::STORAGE | U::COPY_DST);
            if let Some(c) = &m.coherence {
                gpu.queue.write_buffer(&coh, 0, &floats(&c[cw * cr0 * cols..cw * (cr0 * cols + n_in)]));
            }
            let fb = gpu.take("fout", out_size, U::STORAGE | U::COPY_SRC);
            // fringe-rate row sums: input rows x centre columns (a 16-byte dummy without k);
            // Df64Full keeps Sx and Sy as df64 complex numbers (32 bytes)
            let fr_rec = if prec == GpuPrecision::Df64Full { 32 } else { 16 };
            let fr_size = if m.fringe.is_some() { fr_rec * (in_rows * out_c) as u64 } else { 16 };
            let frb = gpu.take("fringe", fr_size, U::STORAGE);
            let (coh, fb, frb) = (sized(&coh, coh_size), sized(&fb, out_size), sized(&frb, fr_size));
            let (mp, mlist, table, mstart) = (whole(mp), whole(mlist), whole(table), whole(mstart));
            let mut entries = vec![(0, &params), (2, &u), (6, &ob), (10, &mp), (11, &mlist), (12, &coh), (13, &table), (14, &fb), (15, &mstart), (16, &frb)];
            if df {
                entries.push((17, &psi));
            }
            let bg = bind(&m.pipeline, &entries);
            let bg_fringe = m.fringe.as_ref().map(|p| (p, bind(p, &[(0, &params), (2, &u), (16, &frb)])));
            (&m.pipeline, bg, fb, coh, frb, bg_fringe)
        });

        // ablation G16: phasor and coarse step first, then the coarse map read back and uploaded
        // again before the rest of the band (the form before the map was kept on the device)
        let pre_done = abl.off(GpuAblation::G16);
        if pre_done {
            let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("phasor+coarse"), timestamp_writes: None });
                let groups = (n_in as u32).div_ceil(PHASOR_WG);
                let gx = groups.min(MAX_GROUPS);
                if !abl.off(GpuAblation::G3) {
                    cp.set_pipeline(&phasor_p);
                    cp.set_bind_group(0, &bg_phasor, &[]);
                    cp.dispatch_workgroups(gx, groups.div_ceil(gx), 1);
                }
                cp.set_pipeline(&coarse_p);
                cp.set_bind_group(0, &bg_coarse, &[]);
                cp.dispatch_workgroups((out_c as u32).div_ceil(SELECT_WG), (coarse_rows as u32).div_ceil(SELECT_WG), 1);
            }
            let back = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("coarse readback"), size: cb_size.next_multiple_of(4), usage: U::MAP_READ | U::COPY_DST, mapped_at_creation: false });
            enc.copy_buffer_to_buffer(&cb.0, 0, &back, 0, cb_size.next_multiple_of(4));
            let idx = gpu.queue.submit([enc.finish()]);
            MapDone::start(dev, &back, idx).await;
            let map = back.get_mapped_range(..).unwrap().to_vec();
            back.unmap();
            gpu.queue.write_buffer(&cb.0, 0, &map);
        }
        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        // debug: a start / end timestamp per pass (k = 0..4) when the device has them
        #[cfg(feature = "progress")]
        let qs = dev.features().contains(wgpu::Features::TIMESTAMP_QUERY).then(|| {
            dev.create_query_set(&wgpu::QuerySetDescriptor { label: None, ty: wgpu::QueryType::Timestamp, count: 12 })
        });
        #[cfg(feature = "progress")]
        let mut k = 0u32;
        let mut pass = |label, p: &wgpu::ComputePipeline, bg: &wgpu::BindGroup, groups: (u32, u32)| {
            #[cfg(feature = "progress")]
            let timestamp_writes = qs.as_ref().map(|q| {
                k += 1;
                wgpu::ComputePassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(2 * k - 2), end_of_pass_write_index: Some(2 * k - 1) }
            });
            #[cfg(not(feature = "progress"))]
            let timestamp_writes = None;
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes });
            pass.set_pipeline(p);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, 1);
        };
        let groups = (n_in as u32).div_ceil(PHASOR_WG);
        let gx = groups.min(MAX_GROUPS);
        let centres = ((out_c as u32).div_ceil(SELECT_WG), (h as u32).div_ceil(SELECT_WG));
        if !pre_done && !abl.off(GpuAblation::G3) {
            pass("phasor", &phasor_p, &bg_phasor, (gx, groups.div_ceil(gx)));
        }
        if !pre_done {
            pass("coarse", &coarse_p, &bg_coarse, ((out_c as u32).div_ceil(SELECT_WG), (coarse_rows as u32).div_ceil(SELECT_WG)));
        }
        if !abl.off(GpuAblation::G13) {
            pass("max_rows", &max_p, &bg_max, ((out_c as u32).div_ceil(SELECT_WG), (coarse_rows as u32).div_ceil(SELECT_WG)));
        }
        pass("refine_select", &select_p, &bg_select, centres);
        if let Some((p, bg, _, _, _, bgf)) = &mmse_pass {
            if let Some((pf, bgf)) = bgf {
                pass("fringe_rows", pf, bgf, ((out_c as u32).div_ceil(SELECT_WG), (in_rows as u32).div_ceil(SELECT_WG)));
            }
            pass("mmse", p, bg, centres);
        }
        let last = mmse_pass.as_ref().map_or(&ob.0, |(_, _, fb, _, _, _)| &fb.0);
        enc.copy_buffer_to_buffer(last, 0, &staging, 0, out_size);
        #[cfg(feature = "progress")]
        let ts = qs.as_ref().map(|q| {
            let resolve = dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: 96, usage: U::QUERY_RESOLVE | U::COPY_SRC, mapped_at_creation: false });
            let read = dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: 96, usage: U::MAP_READ | U::COPY_DST, mapped_at_creation: false });
            enc.resolve_query_set(q, 0..12, &resolve, 0);
            enc.copy_buffer_to_buffer(&resolve, 0, &read, 0, 96);
            read
        });
        let idx = gpu.queue.submit([enc.finish()]);
        #[cfg(feature = "progress")]
        { tm[1] += t.elapsed(); }
        let mut bufs = vec![zb.0, u.0, cb.0, ob.0, rm.0, psi.0];
        if let Some((_, _, fb, coh, frb, _)) = mmse_pass {
            bufs.extend([fb.0, coh.0, frb.0]);
        }
        // two bands in flight: this band's readback is awaited after the next band is submitted,
        // so the host's upload and encoding of one band overlap the passes of the other
        let done = Pending {
            staging, idx, out_size, bufs, r0, h,
            #[cfg(feature = "progress")]
            ts,
            #[cfg(feature = "progress")]
            k,
        };
        if let Some(prev) = pending.replace(done) {
            prev.finish(gpu, &mut sink, #[cfg(feature = "progress")] &mut tm).await;
        }
        // ablation G24b: no pipelining, each band read back before the next is submitted
        if abl.off(GpuAblation::G24B)
            && let Some(cur) = pending.take()
        {
            cur.finish(gpu, &mut sink, #[cfg(feature = "progress")] &mut tm).await;
        }
    }
    if let Some(prev) = pending.take() {
        prev.finish(gpu, &mut sink, #[cfg(feature = "progress")] &mut tm).await;
    }
    #[cfg(feature = "progress")]
    eprintln!("[gpu] {rows}x{cols}, band {band}: host prep {:.1?}, buffers+encode+submit {:.1?}, gpu wait {:.1?}, readback+decode {:.1?}, total {:.1?}",
        tm[0], tm[1], tm[2], tm[3], t_all.elapsed());
    Ok(())
}

/// A submitted band whose readback has not been awaited yet ([`bands`]).
struct Pending {
    staging: wgpu::Buffer,
    idx: wgpu::SubmissionIndex,
    out_size: u64,
    /// The band's pooled buffers, returned when it is done.
    bufs: Vec<wgpu::Buffer>,
    r0: usize,
    h: usize,
    #[cfg(feature = "progress")]
    ts: Option<wgpu::Buffer>,
    #[cfg(feature = "progress")]
    k: u32,
}

impl Pending {
    /// Awaits the band's readback, hands it to `sink` and returns its buffers to the pool.
    async fn finish(self, gpu: &Gpu, sink: &mut impl FnMut(&[u8]), #[cfg(feature = "progress")] tm: &mut [std::time::Duration; 5]) {
        let dev = &gpu.device;
        #[cfg(feature = "progress")]
        let t = std::time::Instant::now();
        MapDone::start(dev, &self.staging, self.idx.clone()).await;
        #[cfg(feature = "progress")]
        let t = { tm[2] += t.elapsed(); std::time::Instant::now() };
        #[cfg(feature = "progress")]
        if let Some(read) = &self.ts {
            MapDone::start(dev, read, self.idx.clone()).await;
            let v: Vec<u64> = read.get_mapped_range(..).unwrap().chunks_exact(8).map(|b| u64::from_ne_bytes(b.try_into().unwrap())).collect();
            let ms = |i: usize| (v[2 * i + 1].saturating_sub(v[2 * i])) as f64 * gpu.queue.get_timestamp_period() as f64 * 1e-6;
            let used = (self.k as usize).min(6);
            let names: &[&str] = match used {
                6 => &["phasor", "coarse", "max_rows", "refine_select", "fringe_rows", "mmse"],
                5 => &["phasor", "coarse", "max_rows", "refine_select", "mmse"],
                _ => &["phasor", "coarse", "max_rows", "refine_select"],
            };
            let list: Vec<String> = (0..used.min(names.len())).map(|i| format!("{} {:.2} ms", names[i], ms(i))).collect();
            eprintln!("[gpu] band rows {}..{}: {} (GPU timestamps)", self.r0, self.r0 + self.h, list.join(", "));
        }
        #[cfg(not(feature = "progress"))]
        let _ = (self.r0, self.h);
        sink(&self.staging.get_mapped_range(..self.out_size).expect("GPU readback not mapped"));
        self.staging.unmap();
        gpu.give(self.bufs);
        gpu.give([self.staging]);
        #[cfg(feature = "progress")]
        { tm[3] += t.elapsed(); }
    }
}

/// Which results [`lee2020_filter_gpu_planes`] reads back.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Outputs {
    /// Only $\hat\psi\_x$: 4 bytes per centre read back.
    PhaseOnly,
    /// $\hat\psi\_x$, $b$, $\vert\rho\vert$, $n$ and the strip width: 16 bytes per centre.
    #[default]
    All,
}

impl Outputs {
    const fn planes(self) -> u32 {
        match self {
            Self::PhaseOnly => 1,
            Self::All => 4,
        }
    }
}

/// GPU result as row-major $f\_{32}$ / `u32` planes of the $(R - 2e) \times (C - 2e)$ centres,
/// the fields of [`Filtered`] (empty except `phase` for [`Outputs::PhaseOnly`]). One plane per
/// field is what the GPU writes, so no per-centre record is built on the host.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FilteredPlanes {
    /// Output rows $R - 2e$.
    pub rows: usize,
    /// Output columns $C - 2e$.
    pub cols: usize,
    /// $\hat\psi\_x \in (-\pi, \pi]$.
    pub phase: Vec<f32>,
    /// MMSE weight $b$.
    pub b: Vec<f32>,
    /// Coherence $\vert\rho\vert$ used.
    pub rho: Vec<f32>,
    /// Pixels in the sigma range.
    pub count: Vec<u32>,
    /// MMSE strip width (0 for $\Omega$ or without a strip rule).
    pub width: Vec<f32>,
    /// df64 modes: the lo part of $\hat\psi\_x$, so that $\hat\psi\_x$ = `phase + phase_lo` (empty in
    /// $f\_{32}$; see [`phase_f64`](Self::phase_f64)).
    pub phase_lo: Vec<f32>,
    /// The precision that produced the result ([`Gpu::effective_precision`]).
    pub precision: GpuPrecision,
}

impl FilteredPlanes {
    /// $\hat\psi\_x$ in $f\_{64}$: hi + lo in df64 modes, the $f\_{32}$ phase widened otherwise.
    pub fn phase_f64(&self) -> Vec<f64> {
        if self.phase_lo.len() == self.phase.len() {
            self.phase.par_iter().zip(&self.phase_lo).map(|(&h, &l)| df64::join(h, l)).collect()
        } else {
            self.phase.par_iter().map(|&h| h as f64).collect()
        }
    }

    /// The records of the CPU API ([`Filtered`], widened to $f\_{64}$).
    ///
    /// # Panics
    ///
    /// If only the phase was read back.
    pub fn to_filtered(&self) -> Array2<Filtered> {
        assert_eq!(self.b.len(), self.phase.len(), "to_filtered needs Outputs::All");
        let mut v = Vec::with_capacity(self.phase.len());
        let lo = self.phase_lo.len() == self.phase.len();
        v.par_extend((0..self.phase.len()).into_par_iter().map(|i| Filtered {
            phase: if lo { df64::join(self.phase[i], self.phase_lo[i]) } else { self.phase[i] as f64 },
            b: self.b[i] as f64,
            rho: self.rho[i] as f64,
            count: self.count[i],
            width: self.width[i] as f64,
        }));
        Array2::from_shape_vec((self.rows, self.cols), v).unwrap()
    }
}

/// The full filter ([`lee2020_filter`](crate::lee2020_filter)) on the GPU with the native kernel:
/// the passes of [`sar_filter_gpu`] followed by the `mmse` pass, from $z$ to $\hat\psi\_x$ on the
/// device, in the context's precision (default df64; see the [module docs](self#precision)).
/// Returns the CPU's records, the phase in $f\_{64}$ ($x\_h + x\_l$);
/// [`lee2020_filter_gpu_planes`] is faster (no per-centre record, optionally phase only).
///
/// # Panics
///
/// As [`lee2020_filter`](crate::lee2020_filter): `coherence` of the wrong length, an unsupported
/// revision side or one larger than $N$, or a trim leaving no value.
#[allow(clippy::too_many_arguments)]
#[cfg(not(target_arch = "wasm32"))]
pub fn lee2020_filter_gpu<T, W: WindowSet>(
    window: &W,
    arr: &[Complex<T>],
    coherence: Option<&[f64]>,
    rows: usize,
    cols: usize,
    noise: &NoiseStats,
    opts: &FilterOptions,
    gpu: &Gpu,
) -> Array2<Filtered>
where
    T: Float + Send + Sync + 'static,
{
    lee2020_filter_gpu_cancellable(window, arr, coherence, rows, cols, noise, opts, gpu, &AtomicBool::new(false)).unwrap()
}

/// [`lee2020_filter_gpu`] that stops with [`Cancelled`] once `cancel` is set (checked between
/// bands; a running band finishes).
#[allow(clippy::too_many_arguments)]
#[cfg(not(target_arch = "wasm32"))]
pub fn lee2020_filter_gpu_cancellable<T, W: WindowSet>(
    window: &W,
    arr: &[Complex<T>],
    coherence: Option<&[f64]>,
    rows: usize,
    cols: usize,
    noise: &NoiseStats,
    opts: &FilterOptions,
    gpu: &Gpu,
    cancel: &AtomicBool,
) -> Result<Array2<Filtered>, Cancelled>
where
    T: Float + Send + Sync + 'static,
{
    lee2020_filter_gpu_planes(window, arr, coherence, rows, cols, noise, opts, gpu, Outputs::All, cancel).map(|p| p.to_filtered())
}

/// [`lee2020_filter_gpu_cancellable`] returning planes ([`FilteredPlanes`]): all fields or, with
/// [`Outputs::PhaseOnly`], only $\hat\psi\_x$ (a quarter of the readback).
#[allow(clippy::too_many_arguments)]
#[cfg(not(target_arch = "wasm32"))]
pub fn lee2020_filter_gpu_planes<T, W: WindowSet>(
    window: &W,
    arr: &[Complex<T>],
    coherence: Option<&[f64]>,
    rows: usize,
    cols: usize,
    noise: &NoiseStats,
    opts: &FilterOptions,
    gpu: &Gpu,
    outputs: Outputs,
    cancel: &AtomicBool,
) -> Result<FilteredPlanes, Cancelled>
where
    T: Float + Send + Sync + 'static,
{
    let band = gpu.band_rows(cols, W::interior(rows, cols).1, W::SIDE / 2, None);
    block_on(run_filter(window, arr, coherence, rows, cols, noise, opts, gpu, band, outputs, None, cancel))
}

/// [`lee2020_filter_gpu_planes`] in `precision` instead of the context's ([`Gpu::set_precision`];
/// `None`: the context's), for callers that share one [`Gpu`] between threads. A df64 mode on a
/// device that fails the self-test runs in $f\_{32}$ ([`FilteredPlanes::precision`] tells).
#[allow(clippy::too_many_arguments)]
#[cfg(not(target_arch = "wasm32"))]
pub fn lee2020_filter_gpu_planes_with_precision<T, W: WindowSet>(
    window: &W,
    arr: &[Complex<T>],
    coherence: Option<&[f64]>,
    rows: usize,
    cols: usize,
    noise: &NoiseStats,
    opts: &FilterOptions,
    gpu: &Gpu,
    outputs: Outputs,
    precision: Option<GpuPrecision>,
    cancel: &AtomicBool,
) -> Result<FilteredPlanes, Cancelled>
where
    T: Float + Send + Sync + 'static,
{
    let band = gpu.band_rows(cols, W::interior(rows, cols).1, W::SIDE / 2, precision);
    block_on(run_filter(window, arr, coherence, rows, cols, noise, opts, gpu, band, outputs, precision, cancel))
}

/// [`lee2020_filter_gpu_planes`] as a future (the WebGPU entry point; natively the same work).
#[allow(clippy::too_many_arguments)]
pub async fn lee2020_filter_gpu_async<T, W: WindowSet>(
    window: &W,
    arr: &[Complex<T>],
    coherence: Option<&[f64]>,
    rows: usize,
    cols: usize,
    noise: &NoiseStats,
    opts: &FilterOptions,
    gpu: &Gpu,
    outputs: Outputs,
) -> FilteredPlanes
where
    T: Float + Send + Sync + 'static,
{
    lee2020_filter_gpu_async_with_precision(window, arr, coherence, rows, cols, noise, opts, gpu, outputs, None).await
}

/// [`lee2020_filter_gpu_async`] in `precision` instead of the context's (`None`: the context's,
/// see [`lee2020_filter_gpu_planes_with_precision`]).
#[allow(clippy::too_many_arguments)]
pub async fn lee2020_filter_gpu_async_with_precision<T, W: WindowSet>(
    window: &W,
    arr: &[Complex<T>],
    coherence: Option<&[f64]>,
    rows: usize,
    cols: usize,
    noise: &NoiseStats,
    opts: &FilterOptions,
    gpu: &Gpu,
    outputs: Outputs,
    precision: Option<GpuPrecision>,
) -> FilteredPlanes
where
    T: Float + Send + Sync + 'static,
{
    let band = gpu.band_rows(cols, W::interior(rows, cols).1, W::SIDE / 2, precision);
    run_filter(window, arr, coherence, rows, cols, noise, opts, gpu, band, outputs, precision, &AtomicBool::new(false)).await.unwrap()
}

/// [`lee2020_filter_gpu_cancellable`] with an explicit band height.
#[allow(clippy::too_many_arguments)]
async fn run_filter<T, W: WindowSet>(
    window: &W,
    arr: &[Complex<T>],
    coherence: Option<&[f64]>,
    rows: usize,
    cols: usize,
    noise: &NoiseStats,
    opts: &FilterOptions,
    gpu: &Gpu,
    band: usize,
    outputs: Outputs,
    prec: Option<GpuPrecision>,
    cancel: &AtomicBool,
) -> Result<FilteredPlanes, Cancelled>
where
    T: Float + Send + Sync + 'static,
{
    if let Some(c) = coherence {
        assert_eq!(c.len(), rows * cols, "coherence raster must have rows * cols elements");
    }
    // the revision only where it is used, as on the CPU
    let needs_revision = opts.variant.uses_revised_centre() || opts.centre == CentreValue::Revised;
    let (k, trim) = match opts.revise {
        Some(k) => {
            assert!(REVISE_SIZES.contains(&k), "revision window side must be one of {REVISE_SIZES:?}, got {k}");
            assert!(k <= W::SIDE, "revision side {k} exceeds the window side {}", W::SIDE);
            let t = opts.trim.unwrap_or(default_trim(k * k));
            assert!(2 * t < k * k, "trim {t} leaves no value of {}", k * k);
            (if needs_revision { k } else { 0 }, t)
        }
        None => (0, 0),
    };
    let (prec, fma) = gpu.resolve(prec).await;
    let df = prec.is_df64();
    let table = noise.table();
    let (rho_max, scale, extra, nodes, nint, mut data, cheb) = noise_table_data(&table, df);
    let variant = match opts.variant {
        MmseVariant::Centre => 0u32,
        MmseVariant::Literal => 1,
        MmseVariant::Anchor => 2,
        MmseVariant::Complex => 3,
    };
    // the MMSE's strips: Omega, then strip q of every candidate width (one set without a rule)
    let m = window.num_windows();
    let mut mlist = Vec::new();
    window.iter_win(m, |dx, dy| mlist.extend([dx, dy]));
    let omega_len = (mlist.len() / 2) as u32;
    let rule = window.strip_rule();
    let n_w = rule.map_or(1, |r| r.widths.len());
    let mut mstart = vec![omega_len];
    for wi in 0..n_w {
        for q in 0..m {
            match rule {
                Some(_) => window.iter_strip(wi, q, |dx, dy| mlist.extend([dx, dy])),
                None => window.iter_win(q, |dx, dy| mlist.extend([dx, dy])),
            }
            mstart.push((mlist.len() / 2) as u32);
        }
    }
    let rule_off = data.len() as u32;
    let (n_psi, n_k) = rule.map_or((0, 0), |r| (r.psi_edges.len() as u32, r.k_edges.len() as u32));
    if let Some(r) = rule {
        if df {
            // the edges as df64 pairs, so that the bins are those of the f64 CPU
            data.extend(r.psi_edges.iter().chain(r.k_edges).flat_map(|&v| df64::split(v)));
        } else {
            data.extend(r.psi_edges.iter().chain(r.k_edges).map(|&v| v as f32));
        }
        data.extend(r.table.iter().map(|&i| i as f32));
    }
    let planes = outputs.planes() + df as u32; // df64: + the lo plane of the phase
    let mut mparams: Vec<u8> = [rho_max[0], scale[0], extra].iter().flat_map(|x| x.to_ne_bytes()).collect();
    let flags = [
        nodes, variant, (opts.centre == CentreValue::Revised) as u32, trim as u32, coherence.is_some() as u32,
        omega_len, m as u32, rule.is_some() as u32, n_psi, n_k, rule_off, planes, nint,
    ];
    mparams.extend(flags.iter().flat_map(|x| x.to_ne_bytes()));
    if df {
        mparams.extend([rho_max[1], scale[1], 0.0, 0.0].iter().flat_map(|x| x.to_ne_bytes()));
    }
    let pipes = gpu.mmse_pipeline(k, &mlist, &mstart, m, prec, fma, cheb);
    let host = MmseHost {
        pipeline: pipes.0,
        fringe: rule.filter(|r| r.uses_fringe_rate()).map(|_| pipes.1),
        _gpu: std::marker::PhantomData,
        mparams,
        mlist,
        mstart,
        table: data,
        coherence: coherence.map(|c| if df { c.par_iter().flat_map_iter(|&v| df64::split(v)).collect() } else { c.par_iter().map(|&v| v as f32).collect() }),
        planes,
    };
    let widths: Vec<f32> = rule.map_or(Vec::new(), |r| r.widths.iter().map(|&w| w as f32).collect());

    let (out_r, out_c) = W::interior(rows, cols);
    let all = outputs == Outputs::All;
    let n_all = if all { out_r * out_c } else { 0 };
    let cap = |n: usize| Vec::<f32>::with_capacity(n);
    let mut p = FilteredPlanes {
        rows: out_r, cols: out_c, phase: cap(out_r * out_c), b: cap(n_all), rho: cap(n_all), count: Vec::with_capacity(n_all), width: cap(n_all),
        phase_lo: cap(if df { out_r * out_c } else { 0 }), precision: prec,
    };
    // each band holds `planes` planes of h * out_c words (df64: the phase's lo plane last)
    bands(window, arr, rows, cols, gpu, band, Some(&host), (prec, fma), cancel, |view| {
        let words = |k: usize, n: usize| view[4 * k * n..4 * (k + 1) * n].par_chunks_exact(4).map(|b| u32::from_ne_bytes(b.try_into().unwrap()));
        let n = view.len() / (4 * host.planes as usize);
        p.phase.par_extend(words(0, n).map(f32::from_bits));
        if df {
            p.phase_lo.par_extend(words(host.planes as usize - 1, n).map(f32::from_bits));
        }
        if all {
            p.b.par_extend(words(1, n).map(f32::from_bits));
            p.rho.par_extend(words(2, n).map(f32::from_bits));
            p.count.par_extend(words(3, n).map(|w| w & 0xffff));
            p.width.par_extend(words(3, n).map(|w| widths.get((w >> 16) as usize).copied().unwrap_or(0.0)));
        }
    })
    .await?;
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::vieira::{PRE_WINDOWS, WINDOW11X11, WINDOW9X9};
    use num_complex::Complex64;
    use std::sync::OnceLock;

    /// Shared context; `None` (tests skipped with a message) on machines without a GPU.
    fn gpu() -> Option<&'static Gpu> {
        static G: OnceLock<Option<Gpu>> = OnceLock::new();
        G.get_or_init(|| Gpu::new().map_err(|e| eprintln!("GPU tests skipped: {e}")).ok()).as_ref()
    }

    /// Deterministic pseudo-random sequence in $[-1, 1)$.
    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    /// $z = A\\, e^{j\psi}$ with random amplitude $A > 0$ and $\psi = f(x, y)$.
    fn image(rows: usize, cols: usize, seed: u64, f: impl Fn(f64, f64) -> f64) -> Vec<Complex<f32>> {
        let mut s = seed;
        (0..rows * cols)
            .map(|k| {
                let (x, y) = ((k % cols) as f64, (k / cols) as f64);
                let a = 0.1 + 10.0 * (lcg(&mut s) + 1.0);
                let z = Complex64::from_polar(a, f(x, y));
                Complex::new(z.re as f32, z.im as f32)
            })
            .collect()
    }

    /// Tolerance of $f\_{32}$ vs $f\_{64}$ on $h$ and $h^2$ (sums of $\le 61$ unit phasors).
    const TOL: f64 = 1e-5;

    /// Pass 1 alone: $\vert e^{j\psi} \vert = 1$, equal to $\cos\psi + j\sin\psi$, robust for
    /// tiny / huge $\vert z \vert$, and $z = 0 \mapsto 1$. Checked through $\Omega$ on a single
    /// centre: with all 25 samples equal to $v$, $h\_\Omega = 1$ iff $\vert v \vert = 1$.
    /// The df64 transforms are exact and the functions accurate on this device.
    #[test]
    fn df64_self_test() {
        let Some(g) = gpu() else { return };
        let c = g.df64_check();
        eprintln!("df64 self-test on {} ({}): {c:?}", g.adapter(), g.backend());
        assert!(matches!(c, Df64Check::Ok { .. }), "{c:?}");
    }

    #[test]
    fn phasor_is_unit_and_robust() {
        let Some(g) = gpu() else { return };
        let m = &*WINDOW11X11;
        for v in [Complex::new(3.0f32, -4.0), Complex::new(1e-30, 1e-30), Complex::new(-1e30, 2e30), Complex::new(0.0, 0.0), Complex::new(0.0, -7.0)] {
            let z = vec![v; 11 * 11];
            let s = sar_filter_gpu(m, &z, 11, 11, g)[(0, 0)];
            assert!((s.coarse.omni_h2 - 1.0).abs() < 1e-6, "{v}: {s:?}");
            assert!((s.coarse.magnitude - 1.0).abs() < 1e-6);
            assert!((s.magnitude - 1.0).abs() < 1e-6);
        }
    }

    /// $e^{j\psi}$ ignores the amplitude: scaling every pixel by its own $A > 0$ only changes
    /// rounding, so values agree to $10^{-6}$ and a decision may flip only at a near-tie
    /// (equal premask magnitudes, or $h\_\Omega \approx h\_{q\_0}$).
    #[test]
    fn amplitude_invariant() {
        let Some(g) = gpu() else { return };
        let m = &*WINDOW11X11;
        let (rows, cols) = (40, 37);
        let f = |x: f64, y: f64| 0.7 * x - 0.4 * y + 0.02 * x * y;
        let a = sar_filter_gpu(m, &image(rows, cols, 1, f), rows, cols, g);
        let b = sar_filter_gpu(m, &image(rows, cols, 2, f), rows, cols, g);
        for (a, b) in a.iter().zip(b.iter()) {
            assert!((a.coarse.magnitude - b.coarse.magnitude).abs() < 1e-6, "{a:?} vs {b:?}");
            assert!((a.coarse.omni_h2 - b.coarse.omni_h2).abs() < 1e-6, "{a:?} vs {b:?}");
            if a.coarse.sector != b.coarse.sector || a.refined != b.refined {
                continue; // sector tie, or an IDW near-tie fed by one: the magnitudes above agree
            }
            if a.window != b.window {
                assert!((a.coarse.omni_h2 - a.magnitude.min(b.magnitude).powi(2)).abs() < 1e-5, "{a:?} vs {b:?}");
                continue;
            }
            assert!((a.magnitude - b.magnitude).abs() < 1e-6, "{a:?} vs {b:?}");
        }
    }

    /// Theory: with fringes along $\theta\_0$, $\psi = k(x \sin\theta\_0 - y \cos\theta\_0)$, the
    /// phase is constant along lines of direction $\theta\_0$ and changes by $k d$ at distance
    /// $d$ across them. With a low fringe rate ($k = 0.25$ rad/px, so a premask wedge stays within
    /// one fringe):
    /// * the sector containing $\theta\_0$ (sector $s$ covers $[\frac{s\pi}{4}, \frac{(s+1)\pi}{4}]$)
    ///   is the most homogeneous, so it wins;
    /// * its centre strip $q\_0$ (angle $\theta\_0$, $\vert d \vert \le \frac{w}{2}$) has
    ///   $h\_{q\_0} \approx 1 - \frac{k^2 \langle d^2 \rangle}{2} > 0.95$, while $\Omega$ reaches
    ///   $\vert d \vert$ up to $2\sqrt{2}$ and is less homogeneous, so the strip is kept.
    ///
    /// The $f\_{64}$ CPU backend must reach the same decisions.
    #[test]
    fn picks_the_fringe_direction() {
        let Some(g) = gpu() else { return };
        let m = &*WINDOW11X11;
        for s in 0..PRE_WINDOWS {
            let q0 = m.pre.sector_center_window(s);
            let t = m.angle(q0);
            let (rows, cols) = (21, 21);
            let z = image(rows, cols, 3, |x, y| 0.25 * (x * t.sin() - y * t.cos()));
            let cpu = crate::sar_filter(m, &z, rows, cols);
            for (sel, c) in sar_filter_gpu(m, &z, rows, cols, g).iter().zip(cpu.iter()) {
                for x in [sel, c] {
                    assert_eq!(x.coarse.sector, s, "theta = {t}: {x:?}");
                    // every neighbour votes for sector s, so the IDW keeps q0
                    assert_eq!(x.refined, q0, "theta = {t}: {x:?}");
                    assert_eq!(x.window, q0, "theta = {t}: {x:?}");
                    assert!(x.magnitude > 0.95 && x.magnitude * x.magnitude > x.coarse.omni_h2, "{x:?}");
                }
            }
        }
    }

    /// Theory: a constant phase makes every window fully coherent, $h = 1$.
    #[test]
    fn constant_phase_is_coherent() {
        let Some(g) = gpu() else { return };
        let z = image(30, 30, 4, |_, _| 2.0);
        for s in sar_filter_gpu(&*WINDOW9X9, &z, 30, 30, g) {
            assert!((s.coarse.magnitude - 1.0).abs() < 1e-5 && (s.magnitude - 1.0).abs() < 1e-5);
            assert!((s.coarse.omni_h2 - 1.0).abs() < 1e-5);
        }
    }

    /// Matches the $f\_{64}$ CPU backend (and hence `cpu` / `single`, which are bit-identical)
    /// on noisy fringes, vieira 11×11 and 9×9 and the paper's windows (both IDW modes), $f\_{32}$
    /// and $f\_{64}$ input: values within rounding,
    /// and every differing decision (sector, IDW $q^\*$, $\Omega$) justified by a near-tie on the
    /// CPU, at most 2 % of the centres (`testutil::assert_matches_cpu`).
    #[test]
    fn matches_cpu_backends() {
        let Some(g) = gpu() else { return };
        for (rows, cols, seed) in [(64, 64, 5), (97, 130, 6), (11, 11, 7), (12, 200, 8), (25, 25, 9)] {
            let z = crate::testutil::noisy_fringes(rows, cols, seed);
            crate::testutil::assert_matches_cpu(&*WINDOW11X11, &z, rows, cols, &sar_filter_gpu(&*WINDOW11X11, &z, rows, cols, g), TOL);
            crate::testutil::assert_matches_cpu(&*WINDOW9X9, &z, rows, cols, &sar_filter_gpu(&*WINDOW9X9, &z, rows, cols, g), TOL);
            // the paper's windows: literal IDW (default) and doubled; vieira with literal
            use crate::model::{lee::LEE2020, windows::{IdwAngle, WithIdw}};
            crate::testutil::assert_matches_cpu(&LEE2020, &z, rows, cols, &sar_filter_gpu(&LEE2020, &z, rows, cols, g), TOL);
            let dbl = WithIdw::new(&LEE2020, IdwAngle::Doubled);
            crate::testutil::assert_matches_cpu(&dbl, &z, rows, cols, &sar_filter_gpu(&dbl, &z, rows, cols, g), TOL);
            let lit = WithIdw::new(&*WINDOW11X11, IdwAngle::Literal);
            crate::testutil::assert_matches_cpu(&lit, &z, rows, cols, &sar_filter_gpu(&lit, &z, rows, cols, g), TOL);
            // f64 input gives the same GPU result (it is uploaded as f32 either way)
            let z64: Vec<Complex<f64>> = z.iter().map(|v| Complex::new(v.re as f64, v.im as f64)).collect();
            assert_eq!(sar_filter_gpu(&*WINDOW11X11, &z64, rows, cols, g), sar_filter_gpu(&*WINDOW11X11, &z, rows, cols, g));
        }
    }

    /// Banding does not change the result (bit for bit), for band heights that do and do not
    /// divide the number of output rows: the coarse halo of $e$ rows (clipped to the map) gives
    /// every band's IDW exactly the neighbours of the whole-image run.
    #[test]
    fn bands_are_seamless() {
        let Some(g) = gpu() else { return };
        let (rows, cols) = (53, 41);
        let z = image(rows, cols, 10, |x, y| 0.9 * x - 0.2 * y + (0.3 * x * y).sin());
        let stop = AtomicBool::new(false);
        let whole = block_on(run(&*WINDOW11X11, &z, rows, cols, g, usize::MAX, None, &stop)).unwrap();
        for band in [1, 2, 7, 43] {
            assert_eq!(block_on(run(&*WINDOW11X11, &z, rows, cols, g, band, None, &stop)).unwrap(), whole, "band {band}");
        }
    }

    #[test]
    fn empty_and_cancel() {
        let Some(g) = gpu() else { return };
        let z = image(10, 40, 1, |x, _| x);
        assert_eq!(sar_filter_gpu(&*WINDOW11X11, &z, 10, 40, g).dim(), (0, 30));
        assert_eq!(sar_filter_gpu::<f32, _>(&*WINDOW11X11, &[], 0, 0, g).dim(), (0, 0));
        let z = image(30, 30, 1, |x, _| x);
        assert_eq!(sar_filter_gpu_cancellable(&*WINDOW11X11, &z, 30, 30, g, &AtomicBool::new(true)), Err(Cancelled));
    }

    /// Compares [`lee2020_filter_gpu`] with the $f\_{64}$ CPU filter: returns the share of centres
    /// whose phase differs by more than $10^{-3}$ rad (wrapped), whose count differs, and the
    /// median phase difference.
    fn filter_diff<W: WindowSet>(w: &W, z: &[Complex<f32>], coh: Option<&[f64]>, rows: usize, cols: usize, opts: &FilterOptions, g: &Gpu) -> (f64, f64, f64) {
        let noise = crate::noise::NoiseConfig::new(4.0).build();
        let a = lee2020_filter_gpu(w, z, coh, rows, cols, &noise, opts, g);
        let b = crate::lee2020_filter_par(w, z, coh, rows, cols, &noise, opts);
        assert_eq!(a.dim(), b.dim());
        let n = a.len().max(1) as f64;
        let mut d: Vec<f64> = a.iter().zip(b.iter()).map(|(a, b)| {
            let x = a.phase - b.phase;
            (x - std::f64::consts::TAU * (x / std::f64::consts::TAU).round()).abs()
        }).collect();
        let phase = d.iter().filter(|&&x| x > 1e-3).count() as f64 / n;
        let count = a.iter().zip(b.iter()).filter(|(a, b)| a.count != b.count).count() as f64 / n;
        for (a, b) in a.iter().zip(b.iter()) {
            assert!(a.phase > -std::f64::consts::PI - 1e-6 && a.phase <= std::f64::consts::PI + 1e-6, "{a:?}");
            assert!((a.rho - b.rho).abs() < 1e-5, "{a:?} vs {b:?}");
        }
        d.sort_by(f64::total_cmp);
        (phase, count, d.get(d.len() / 2).copied().unwrap_or(0.0))
    }

    /// Every option against the CPU (`lee2020_filter_par`): 4 variants $\times$ 2 centre values
    /// $\times$ 3 window sets, on noisy fringes and on near-uniform noise ($\vert\rho\vert$ small:
    /// many pixels sit near a sigma-range boundary). The values agree to $f\_{32}$ rounding
    /// (median $\vert\Delta\hat\psi\vert < 10^{-6}$); a centre may differ only where a selection
    /// near-tie, a pixel on a range boundary or a rank tie of the revision flips on $f\_{32}$ vs
    /// $f\_{64}$: at most 0.5 % of the centres.
    #[test]
    fn filter_matches_cpu() {
        let Some(g) = gpu() else { return };
        use crate::model::lee::LEE2020;
        let mut s = 31;
        let (rows, cols) = (73, 91);
        let noise: Vec<f64> = (0..rows * cols).map(|_| lcg(&mut s)).collect();
        let data = [
            (97, 130, crate::testutil::noisy_fringes(97, 130, 21)),
            (rows, cols, image(rows, cols, 32, |x, y| 0.3 * x + 3.0 * noise[y as usize * cols + x as usize])),
        ];
        for (rows, cols, z) in &data {
            for variant in [MmseVariant::Centre, MmseVariant::Literal, MmseVariant::Anchor, MmseVariant::Complex] {
                for centre in [CentreValue::Observed, CentreValue::Revised] {
                    let o = FilterOptions { variant, centre, ..Default::default() };
                    for (name, (phase, count, median)) in [
                        ("vieira9", filter_diff(&*WINDOW9X9, z, None, *rows, *cols, &o, g)),
                        ("vieira11", filter_diff(&*WINDOW11X11, z, None, *rows, *cols, &o, g)),
                        ("lee", filter_diff(&LEE2020, z, None, *rows, *cols, &o, g)),
                    ] {
                        assert!(phase <= 5e-3 && count <= 5e-3 && median < 1e-6, "{name} {o:?}: {phase} {count} {median}");
                    }
                }
            }
        }
    }

    /// Feature `ablation`: every GPU optimization switched off on its own ([`GpuAblation`])
    /// reproduces the library's result in $f\_{32}$ and df64, bit for bit, except the switches of
    /// [`GpuAblation::ROUNDING`] (G3, G23c), which stay within rounding. 600 rows: two bands, so the band
    /// pipelining (G24b) and the per-band coarse round trip (G16) are exercised.
    #[cfg(feature = "ablation")]
    #[test]
    fn ablation_switches_keep_the_result() {
        let Some(g) = gpu() else { return };
        let (rows, cols) = (600, 160);
        let z = crate::testutil::noisy_fringes(rows, cols, 51);
        let noise = crate::noise::NoiseConfig::new(4.0).build();
        let o = FilterOptions::default();
        for prec in [GpuPrecision::F32, GpuPrecision::Df64Full] {
            let run = |a: GpuAblation| {
                g.set_ablation(a);
                let p = lee2020_filter_gpu_planes_with_precision(&*WINDOW11X11, &z, None, rows, cols, &noise, &o, g, Outputs::PhaseOnly, Some(prec), &AtomicBool::new(false)).unwrap();
                p.phase_f64()
            };
            let base = run(GpuAblation::NONE);
            for (id, bit, _) in GpuAblation::ITEMS {
                let v = run(GpuAblation::only(bit));
                assert_eq!(v.len(), base.len());
                let max = v.iter().zip(&base).map(|(a, b)| {
                    let x = a - b;
                    (x - std::f64::consts::TAU * (x / std::f64::consts::TAU).round()).abs()
                }).fold(0.0f64, f64::max);
                if GpuAblation::ROUNDING & bit != 0 {
                    // host phasors, or the trimmed sum in window instead of sorted order: rounding only
                    let tol = if prec.is_df64() { 1e-9 } else { 1e-3 };
                    assert!(max < tol, "{id} {prec:?}: max |dpsi| {max:e}");
                } else {
                    assert!(v.iter().zip(&base).all(|(a, b)| a.to_bits() == b.to_bits()), "{id} {prec:?}: max |dpsi| {max:e}, not bit-identical");
                }
                eprintln!("{id:5} {prec:?}: max |dpsi| {max:.3e}");
            }
            g.set_ablation(GpuAblation::NONE);
        }
    }

    /// The coherence raster replaces $h\_{\hat q}$ as $\vert\rho\vert$ (read at the centre of every
    /// band), and every revision side, or none, matches the CPU.
    #[test]
    fn filter_options_match_cpu() {
        let Some(g) = gpu() else { return };
        let (rows, cols) = (64, 80);
        let z = crate::testutil::noisy_fringes(rows, cols, 41);
        let mut s = 42;
        let coh: Vec<f64> = (0..rows * cols).map(|_| 0.5 + 0.49 * lcg(&mut s)).collect();
        for revise in [None, Some(3), Some(5), Some(7), Some(9), Some(11)] {
            for trim in [None, Some(1)] {
                let o = FilterOptions { revise, trim, ..Default::default() };
                for c in [None, Some(&coh[..])] {
                    let (phase, count, median) = filter_diff(&*WINDOW11X11, &z, c, rows, cols, &o, g);
                    assert!(phase <= 5e-3 && count <= 5e-3 && median < 1e-6, "{o:?} coherence {}: {phase} {count} {median}", c.is_some());
                }
            }
        }
    }

    /// The adaptive strip width ([`ADAPTIVE9`](crate::model::vieira::ADAPTIVE9), 11×11) and fixed
    /// MMSE widths agree with the CPU: phase as in [`filter_matches_cpu`], and the width chosen per
    /// pixel the same except where $\hat k$ or $\psi\_\xi$ ($f\_{32}$ vs $f\_{64}$) sits on a bin edge:
    /// at most 0.5 % of the centres.
    #[test]
    fn adaptive_width_matches_cpu() {
        let Some(g) = gpu() else { return };
        use crate::model::vieira::{ADAPTIVE11, ADAPTIVE9, FIXED9};
        let noise = crate::noise::NoiseConfig::new(4.0).build();
        let mut s = 61;
        let (rows, cols) = (80, 96);
        let noise_px: Vec<f64> = (0..rows * cols).map(|_| lcg(&mut s)).collect();
        let coh: Vec<f64> = (0..rows * cols).map(|k| 0.3 + 0.65 * ((k * 7 % 101) as f64 / 101.0)).collect();
        let data = [
            crate::testutil::noisy_fringes(rows, cols, 62),
            image(rows, cols, 63, |x, y| 0.6 * x + 0.02 * y * y + 1.5 * noise_px[y as usize * cols + x as usize]),
        ];
        for z in &data {
            for c in [None, Some(&coh[..])] {
                let o = FilterOptions::default();
                macro_rules! cmp {
                    ($w:expr) => {{
                        let (phase, count, median) = filter_diff($w, z, c, rows, cols, &o, g);
                        assert!(phase <= 5e-3 && count <= 5e-3 && median < 1e-6, "{phase} {count} {median}");
                        let a = lee2020_filter_gpu($w, z, c, rows, cols, &noise, &o, g);
                        let b = crate::lee2020_filter_par($w, z, c, rows, cols, &noise, &o);
                        let differ = a.iter().zip(b.iter()).filter(|(a, b)| a.width != b.width).count();
                        assert!(differ as f64 <= 5e-3 * a.len() as f64, "width differs at {differ} of {}", a.len());
                    }};
                }
                cmp!(&ADAPTIVE9);
                cmp!(&ADAPTIVE11);
                cmp!(&FIXED9[0]);
                cmp!(&FIXED9[10]);
            }
        }
    }

    /// Theory: a constant phase $\psi\_0$ keeps every pixel in range with $\mathrm{var} = 0$, so
    /// $b = 0$ and $\hat\psi = \psi\_0$, with the full window counted.
    #[test]
    fn filter_constant_phase() {
        let Some(g) = gpu() else { return };
        let noise = crate::noise::NoiseConfig::new(4.0).build();
        let z = image(30, 30, 4, |_, _| -2.5);
        for x in lee2020_filter_gpu(&*WINDOW9X9, &z, None, 30, 30, &noise, &FilterOptions::default(), g) {
            assert!((x.phase + 2.5).abs() < 1e-6 && x.b == 0.0 && x.count > 0 && (x.rho - 1.0).abs() < 1e-5, "{x:?}");
        }
    }

    /// Banding does not change the full filter's result (bit for bit), with a coherence raster
    /// (sliced per band) and the 3×3 revision.
    #[test]
    fn filter_bands_are_seamless() {
        let Some(g) = gpu() else { return };
        let (rows, cols) = (47, 39);
        let z = crate::testutil::noisy_fringes(rows, cols, 51);
        let coh: Vec<f64> = (0..rows * cols).map(|k| 0.3 + 0.6 * ((k % 17) as f64 / 17.0)).collect();
        let noise = crate::noise::NoiseConfig::new(2.0).build();
        let (o, stop) = (FilterOptions::default(), AtomicBool::new(false));
        let whole = block_on(run_filter(&*WINDOW9X9, &z, Some(&coh), rows, cols, &noise, &o, g, usize::MAX, Outputs::All, None, &stop)).unwrap();
        for band in [1, 3, 10, 38] {
            assert_eq!(block_on(run_filter(&*WINDOW9X9, &z, Some(&coh), rows, cols, &noise, &o, g, band, Outputs::All, None, &stop)).unwrap(), whole, "band {band}");
        }
    }

    /// Planes: phase-only equals the phase plane of the full readback, which equals the records,
    /// and the pooled buffers (larger ones reused for a smaller image, then grown again) change
    /// nothing, with or without a coherence raster.
    #[test]
    fn planes_phase_only_and_pool() {
        let Some(g) = gpu() else { return };
        let (noise, o) = (crate::noise::NoiseConfig::new(4.0).build(), FilterOptions::default());
        let stop = AtomicBool::new(false);
        let w = &crate::model::vieira::ADAPTIVE9;
        let run = |rows: usize, cols: usize, coh: bool, out: Outputs| {
            let z = image(rows, cols, 3, |x, y| 0.4 * x - 0.2 * y + (0.05 * x * y).sin());
            let c: Vec<f64> = (0..rows * cols).map(|k| 0.3 + 0.6 * ((k % 17) as f64 / 17.0)).collect();
            lee2020_filter_gpu_planes(w, &z, coh.then_some(&c[..]), rows, cols, &noise, &o, g, out, &stop).unwrap()
        };
        for coh in [false, true] {
            let big = run(90, 110, coh, Outputs::All);
            let small = run(40, 50, coh, Outputs::All);
            let phase = run(40, 50, coh, Outputs::PhaseOnly);
            assert_eq!((phase.b.len(), phase.count.len()), (0, 0));
            assert_eq!(phase.phase, small.phase);
            assert_eq!(run(90, 110, coh, Outputs::All), big);
            assert_eq!(small, run(40, 50, coh, Outputs::All));
            let z = image(40, 50, 3, |x, y| 0.4 * x - 0.2 * y + (0.05 * x * y).sin());
            let c: Vec<f64> = (0..40 * 50).map(|k| 0.3 + 0.6 * ((k % 17) as f64 / 17.0)).collect();
            assert_eq!(small.to_filtered(), lee2020_filter_gpu(w, &z, coh.then_some(&c[..]), 40, 50, &noise, &o, g));
        }
    }

    /// Agreement of one precision with the $f\_{64}$ CPU: (median, 99th percentile and maximum
    /// $\vert\Delta\hat\psi\vert$, share of centres off by more than $10^{-3}$, share with a different
    /// count, share with a different selection).
    fn mode_diff<W: WindowSet>(w: &W, z: &[Complex<f32>], coh: Option<&[f64]>, rows: usize, cols: usize, opts: &FilterOptions, g: &Gpu, prec: GpuPrecision) -> [f64; 6] {
        let noise = crate::noise::NoiseConfig::new(4.0).build();
        let stop = AtomicBool::new(false);
        let band = g.band_rows(cols, W::interior(rows, cols).1, W::SIDE / 2, Some(prec));
        let a = block_on(run_filter(w, z, coh, rows, cols, &noise, opts, g, band, Outputs::All, Some(prec), &stop)).unwrap().to_filtered();
        let b = crate::lee2020_filter_par(w, z, coh, rows, cols, &noise, opts);
        let sa = block_on(run(w, z, rows, cols, g, band, Some(prec), &stop)).unwrap();
        let sb = crate::sar_filter_par(w, z, rows, cols, crate::DEFAULT_BLOCK);
        let n = a.len().max(1) as f64;
        let mut d: Vec<f64> = a.iter().zip(b.iter()).map(|(a, b)| {
            let x = a.phase - b.phase;
            (x - std::f64::consts::TAU * (x / std::f64::consts::TAU).round()).abs()
        }).collect();
        let off = d.iter().filter(|&&x| x > 1e-3).count() as f64 / n;
        let count = a.iter().zip(b.iter()).filter(|(a, b)| a.count != b.count).count() as f64 / n;
        let sel = sa.iter().zip(sb.iter()).filter(|(a, b)| (a.coarse.sector, a.refined, a.window) != (b.coarse.sector, b.refined, b.window)).count() as f64 / n;
        d.sort_by(f64::total_cmp);
        let q = |p: f64| d.get(((d.len() as f64 - 1.0) * p) as usize).copied().unwrap_or(0.0);
        [q(0.5), q(0.99), q(1.0), off, count, sel]
    }

    /// Each precision against the $f\_{64}$ CPU on noisy fringes and near-uniform noise, every
    /// window set, adaptive width, with and without a coherence raster (prints the table of
    /// `precision.md`). df64 must be at least as close as $f\_{32}$, `Df64Full` must agree to
    /// $10^{-10}$ rad in the median, and its decisions may differ only at rare exact near-ties.
    #[test]
    fn precision_modes_vs_cpu() {
        let Some(g) = gpu() else { return };
        if !g.df64_supported() {
            eprintln!("df64 unsupported on {}: skipped", g.adapter());
            return;
        }
        use crate::model::lee::LEE2020;
        use crate::model::vieira::ADAPTIVE9;
        let mut s = 71;
        let (rows, cols) = (160, 192);
        let noise: Vec<f64> = (0..rows * cols).map(|_| lcg(&mut s)).collect();
        let coh: Vec<f64> = (0..rows * cols).map(|k| 0.3 + 0.65 * ((k * 7 % 101) as f64 / 101.0)).collect();
        let fr = crate::testutil::noisy_fringes(rows, cols, 72);
        let un = image(rows, cols, 73, |x, y| 0.3 * x + 3.0 * noise[y as usize * cols + x as usize]);
        let o = FilterOptions::default();
        eprintln!("{:<28} {:<10} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9}", "case", "precision", "median", "p99", "max", ">1e-3", "count", "select");
        for (name, z) in [("fringes", &fr), ("noise", &un)] {
            for c in [None, Some(&coh[..])] {
                macro_rules! case {
                    ($wn:expr, $w:expr) => {{
                        let r: Vec<[f64; 6]> = [GpuPrecision::F32, GpuPrecision::Df64Sums, GpuPrecision::Df64Full]
                            .iter()
                            .map(|&p| {
                                let r = mode_diff($w, z, c, rows, cols, &o, g, p);
                                let label = format!("{name}/{}{}", $wn, if c.is_some() { "/coh" } else { "" });
                                eprintln!("{label:<28} {:<10} {:>9.2e} {:>9.2e} {:>9.2e} {:>9.2e} {:>9.2e} {:>9.2e}", p.name(), r[0], r[1], r[2], r[3], r[4], r[5]);
                                r
                            })
                            .collect();
                        let (f, su, fu) = (r[0], r[1], r[2]);
                        assert!(fu[0] < 1e-10, "{name} {}: Df64Full median {}", $wn, fu[0]);
                        assert!(su[0] <= f[0] && fu[0] <= f[0], "{name} {}: df64 not closer: {r:?}", $wn);
                        assert!(fu[3] <= f[3] && fu[5] <= f[5].max(1e-3), "{name} {}: {r:?}", $wn);
                    }};
                }
                case!("vieira9", &*WINDOW9X9);
                case!("adaptive9", &ADAPTIVE9);
                case!("lee", &LEE2020);
            }
        }
    }

    #[test]
    fn filter_empty_cancel_and_checks() {
        let Some(g) = gpu() else { return };
        let (noise, o) = (crate::noise::NoiseConfig::new(4.0).build(), FilterOptions::default());
        let z = image(8, 40, 1, |x, _| x);
        assert_eq!(lee2020_filter_gpu(&*WINDOW9X9, &z, None, 8, 40, &noise, &o, g).dim(), (0, 32));
        let z = image(30, 30, 1, |x, _| x);
        assert_eq!(lee2020_filter_gpu_cancellable(&*WINDOW9X9, &z, None, 30, 30, &noise, &o, g, &AtomicBool::new(true)), Err(Cancelled));
        let big = FilterOptions { revise: Some(11), ..o };
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| lee2020_filter_gpu(&*WINDOW9X9, &z, None, 30, 30, &noise, &big, g))).is_err());
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| lee2020_filter_gpu(&*WINDOW9X9, &z, Some(&[0.5; 3]), 30, 30, &noise, &o, g))).is_err());
    }
}
