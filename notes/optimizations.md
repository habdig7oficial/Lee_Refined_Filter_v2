# Implementation optimizations

Optimizations in this implementation of the refined Lee filter that are **not** part of the
reference papers. Left out on purpose:

- **Lee et al. (2020):** the 4 preprocessing windows, the 20 directional windows, the
  omnidirectional window $\Omega$ and the IDW weights.
- **Chao et al. (2013):** the refined filter itself.
- **Vieira et al. (2026):** the per-window coordinate lists ($O(n^2) \to O(n)$) and the $D_4$
  storage of the masks.

All of those are implemented too, as the papers describe.

Unless stated otherwise, timings are end-to-end `sar_filter` from a raw `complex64` image of
2048×2048 noisy fringes with an 11×11 window, measured with Criterion (`cargo bench -p app`) on
the development Mac (Apple silicon, integrated GPU). "single" is one CPU thread, "cpu" is rayon
on all cores. Items 1–10 were measured before the IDW refinement (Step 1) existed; the current
end-to-end numbers are in [Current timings](#current-timings).

## Summary

| # | Optimization | Where | Effect (2048²) | Results |
|---|---|---|---|---|
| 1 | Shared-point atoms | `PreMask::narrow_down_with`, `gpu/select.wgsl` | single 1.437 s → 0.971 s, cpu 257 → 178 ms (−30 to −33 %); GPU unchanged | bit-identical across CPU paths |
| 2 | Native sparse GPU kernel | `lib/src/gpu` | 56 ms vs 232 ms Burn, 258 ms cpu | $f_{32}$, ≈ $10^{-6}$ from CPU |
| 3 | $e^{j\psi} = z / \vert z \vert$ on the device | `gpu/select.wgsl` | removes a host pass and the $f_{64}$ upload | more accurate than `atan2`/`cos`/`sin` on GPU |
| 4 | Burn `conv2d` channel padding to a multiple of 4 *(Burn removed)* | was `parallel::kernels` | Burn fused 530 → ≈ 250 ms | identical (zero channels) |
| 5 | Closed-form premask geometry | `premask::in_wedge` | compile time only | same point sets |
| 6 | Radial $C_{ck}$ table | `cck.rs` | 51 instead of 121 entries ($N = 11$) | exact |
| 7 | Squared-magnitude comparisons | all selection kernels | one `sqrt` per decision | identical decisions |
| 8 | One bounds check per window | `MaskList::sum_at_unchecked`, `mean_at` | removes per-point checks in window sums | identical |
| 9 | Tiled parallel CPU (rayon) | `image.rs`, `select.rs` | ≈ 5.5× over single | bit-identical to single |
| 10 | GPU row bands | `gpu::run` | none (enables large images) | bit-identical for any band height |
| 11 | IDW with 4 accumulators | `refine.rs` | no trigonometry or complex arithmetic per neighbour | exact reformulation |
| 12 | Independent IDW accumulators (no data-dependent store) | `MaskList::refine_soa` | IDW single 1.48 s → 0.77 s (−48 %), cpu 171 → 115 ms | bit-identical |
| 13 | Separable exact max map | `refine::max_map` | $2(2e + 1)$ comparisons per centre instead of $N^2$ | exact (max does not round) |
| 14 | Centre excluded by $T_{idw}(0) = 0$ | `cck::idw_table` | no centre test in the IDW loop | exact |
| 15 | Burn IDW by shifted slices (not `unfold4d`) *(Burn removed)* | was `parallel::sar_filter_burn_core` | Burn 3.74 s → 0.885 s (−76 %) | same arithmetic |
| 16 | Coarse map kept on the device | `gpu/select.wgsl` | no readback between coarse step, IDW and selection | identical |
| 17 | Noise tables instead of per-pixel integration | `noise::NoiseTable` | $(\psi_\xi, \sigma_v^2)$ per pixel: 159 µs → 27 ns (≈ 5900×); one-off build 19–36 ms at the default $n = 1024$ (6–11 ms at 256) | $\le 2.1 \cdot 10^{-10}$ rad / $1.6 \cdot 10^{-10}$ rel. at $n = 1024$ (fourth-order slopes, 28) |
| 18 | Lee pdf via the connection formula | `noise::lee` | $O(L)$ terms in every regime, no overflow for any $L$, no tail cancellation | more accurate than the direct formula |
| 19 | Revised centre: sorter chosen by measurement, $O(n)$ selection for large windows | `model::lee::revise` | 3×3: network 56 ms vs Rust `sort` 66 ms (1024², 1 thread); 11×11: select 541 ms vs `sort` 1111 ms | network bit-identical; select $\le 10^{-14}$ |
| 22 | GPU host: async core, buffer pool, planar output | `gpu::bands`, `Gpu::take`, `mmse.wgsl` | full filter gpu 2048²: 74.9 → 45.0 ms (adaptive 9×9; 41.9 ms phase only) | identical results (tested) |
| 23 | GPU kernels: window set compiled in, separable max / fringe rate, revision network | `gpu::set_pipelines`, `max_rows`, `fringe_rows`, `revise_network` | GPU passes 36.4 → 12.8 ms (2048², adaptive 9×9) | identical except the fringe-rate summation order (tested) |
| 24 | GPU: strips compiled in, band overlap, packed record | `mmse_points`, `bands` | phase only end to end 18.0 → 13.8 ms (2048²), 5.6 → 4.2 ms (1024²); the adaptive strip switches were reverted in 27 | |
| 25 | CPU: precomputed offsets, IDW lanes, 25-comparator network | `mmse::Offsets`, `coarse::AtomOffsets`, `select::WinOffsets`, `refine_soa_lanes`, `revise::NET9` | CPU stage sum 396 → 293 ms (rayon) | bit-identical |
| 26 | WebAssembly: cached noise table, one GPU band, threads | `binds/wasm` | WebGPU (Deno) 2048²: 174 → 55 ms; CPU 11 threads 445 ms vs 2568 ms on 1 | CPU bit-identical to `lib`; GPU as native |
| 28 | Finer noise table: $n$ configurable, 1024 by default, fourth-order slopes | `noise::table`, `NoiseConfig::table_size` | build 6.9 → 25 ms native, 71 → 281 ms wasm ($L = 4$, once per setting); filter time unchanged (±1.5 %) on every architecture; 256 kept for the $f_{32}$ GPU | interpolation error $4 \cdot 10^{-6}$ → $2 \cdot 10^{-10}$ rad |
| 29 | Double-$f_{32}$ (df64) GPU kernels, default | `gpu/df64.wgsl`, `select_df64.wgsl`, `mmse_df64.wgsl` | 2048², phase only: 26.2 → 87.0 ms on Metal (3.3×), 40 → 405 ms on WebGPU in Deno (≈ 10×); f32 path unchanged (15.2 ms `gpu_profile`, as before) | median $\vert\Delta\hat\psi\vert$ $7 \cdot 10^{-8}$ → $3 \cdot 10^{-15}$ rad; 0 instead of 13 centres off by $\gt 10^{-3}$ |
| 27 | GPU on real interferograms: generic strip loops instead of generated switches | `select.wgsl`, `gpu::mmse_points` | swiss_alps 96 Mpx: 1141 → 426 ms; Sentinel-1 2048² crop 44.6 → 20.1 ms (phase only, coherence raster); synthetic 2048² 13.8 → 15.3 ms | adaptive MMSE sums back in list order (tested) |

Tried and dropped or neutral: see [Tried, not kept](#tried-not-kept).

---

## 1. Shared-point atoms

The 4 premask windows overlap heavily, and $\Omega$ lies inside their union. Split the window
into **atoms**: groups of points with the same membership mask
$m \subseteq \{K_0, K_1, K_2, K_3, \Omega\}$. Each atom $A_m$ is read and summed once, then added
to every window containing it:

$$\Sigma_s = \sum_{m \ni s} \Sigma_{A_m}, \qquad \Sigma_\Omega = \sum_{m \ni \Omega} \Sigma_{A_m}.$$

- **Reads:** for $N = 11$ the union is the whole window and has 13 non-empty atoms, so reads drop
  from $4 \cdot 61 + 25 = 269$ to $121$ per pixel. For $N = 9$ they drop from $205$ to $81$; for
  $N = 21$, from $709$ to $441$.
- **Tables:** built at compile time (`total_atom_count`, `build_atoms`), with membership from the
  closed-form geometry.
- **Tests:** the atoms rebuild every sector exactly as the $D_4$ walk defines it, plus $\Omega$,
  with no point in two atoms (`atoms_partition_the_windows`).
- **Accuracy:** only the grouping of the additions changes. Any summation order of $n$ terms
  satisfies
  $\vert \hat\Sigma - \Sigma \vert \le \sqrt{2}\,\gamma_{n-1} \sum_k \vert u_k \vert$ with
  $\gamma_k = k\varepsilon / (1 - k\varepsilon)$ (Higham, §4.2). Against a compensated
  (Neumaier) sum, the worst observed error on $h^2$ is $1.1 \times 10^{-16}$
  (`grouped_sums_match_the_real_sum`).
- **GPU:** no measurable effect (55.9 ms before and after); the GPU run is bound by
  host ↔ device transfers. Kept for exact CPU/GPU order parity.

## 2. Native sparse GPU kernel

Burn's `conv2d` evaluates every window as a dense $N \times N$ kernel: for 25 windows padded to
28 channels, that is $28 \cdot 121 \cdot 2 \approx 6800$ multiply-adds per pixel, mostly against
zeros. The WGSL kernel (`lib/src/gpu`) instead follows the CPU algorithm:

- one invocation per centre;
- the same point lists as the CPU, in the same order (atoms, then the one strip $q_0$);
- $121 + 33 = 154$ reads per pixel.

| 2048² | single | cpu | Burn | native GPU |
|---|---|---|---|---|
| time | 0.971 s | 178 ms | 232 ms | **56 ms** |

It computes in $f_{32}$, since Metal has no $f_{64}$. Tests require every value to be within
$10^{-5}$ of the $f_{64}$ CPU result, and every differing decision to be a near-tie on the CPU
(`matches_cpu_backends`).

## 3. Phasor without trigonometry, on the device

The CPU computes $e^{j\psi} = \cos(\arg z) + j \sin(\arg z)$. Both GPU paths use the equivalent

$$e^{j\psi} = \frac{z / a}{\vert z / a \vert}, \qquad a = \max(\vert \Re z \vert, \vert \Im z \vert), \qquad e^{j\psi} = 1 \text{ if } z = 0.$$

- **No trigonometry:** avoids the GPU's approximate `atan2`, `cos` and `sin`.
- **No overflow:** scaling by $a$ keeps $\vert z/a \vert^2 \in [1, 2]$, so no finite $z$
  overflows or underflows in $f_{32}$.
- **Zero:** $z = 0$ maps to 1, matching $\arg 0 = 0$ on the CPU.
- **Upload:** the raw $z$ is uploaded once. For `complex64` input that needs no copy on the host.

## 4. Burn `conv2d`: channel count multiple of 4 (Burn backend removed)

wgpu's `conv2d` takes a much slower path when the number of output channels is not a multiple
of 4 (2048², bare convolution + readback):

| channels | 4 | 5 | 20 | 21 | 24 | 25 | 28 |
|---|---|---|---|---|---|---|---|
| ms | 31 | 85 | 130 | 392 | 142 | 464 | 194 |

Kernels are padded with all-zero channels (`CHANNEL_ALIGN = 4`); the padding channels are never
read. Fused Burn selection: 530 → ≈ 250 ms.

## 5. Closed-form premask geometry

The premask wedge was built as a triangle plus mitred stroke quads, which took up to 7
point-in-triangle tests per lattice point. A convex polygon united with its mitred outward edge
strips is the polygon with every edge moved outward by $t$, so inside the window

$$(x, y) \in W \iff y \ge -t \ \land\ y - x \le \sqrt{2}\, t.$$

Same point sets for every $N$ and $t$, checked against the old construction in the tests. It
also gives the membership test used by the atoms (1).

## 6. Radial $C_{ck}$ table

$C_{ck} = 1 / \sqrt{\Delta x^2 + \Delta y^2}$ depends only on $r^2 = \Delta x^2 + \Delta y^2$. It
is stored as $T[r^2]$, $r^2 \in [0, 2e^2]$: 51 entries instead of 121 for $N = 11$, read as
$T[\Delta x^2 + \Delta y^2]$ with no centre offset, absolute value or branch.

## 7. Squared magnitudes

Every comparison ($\arg\max_s h_s$, $h_\Omega > h_q$) uses $h^2 = \vert \Sigma \vert^2 / n^2$.
Only the reported winner pays a `sqrt`. The decisions are identical, because $h \ge 0$.

## 8. One bounds check per window

`MaskList::mean_at` checks once that the whole $N \times N$ window fits the image, then sums
with unchecked reads (`sum_at_unchecked`). The selection kernel calls the unchecked version
directly, since every visited centre is interior by construction.

## 9. Tiled parallel CPU

- **`narrow_down_par`:** splits the output into $32 \times 64$ tiles. Each tile reads only its
  $(b_h + 2e)(b_w + 2e)$ input patch, about 50 KiB for $N = 11$, which stays in L1/L2.
- **`select_par`:** one task per output row.
- **Results:** every centre runs the same kernel as the sequential path, so results are
  bit-identical to `single`.
- **Speed:** about 5.5× over single at 2048² (0.971 s → 178 ms).

## 10. GPU row bands

The image is processed in bands of rows, each sized to fit the device's storage-buffer limits,
so images of any size work. Every centre runs the same kernel, so the result is bit-identical
for any band height (`bands_are_seamless`).

## 11. IDW with 4 accumulators

The coarse step gives every centre one of only 4 directions $\gamma_s$, so the IDW sum (doubled
angle, see `refine.rs`)

$$E_c = \sum_k c_{ck}\, d_{ck}\, e^{j2\gamma_k} = \sum_{s=0}^{3} W_s\, e^{j2\gamma_s}, \qquad
  W_s = \sum_{k:\ s_k = s} c_{ck}\, d_{ck}.$$

The neighbourhood loop only adds real weights into 4 accumulators; the 4 values
$e^{j2\gamma_s}$ are computed once per call. The normalisation of eq. 8 is skipped because a
positive factor does not change $\arg E_c$.

## 12. Independent IDW accumulators

`w[sector] += v` has a data-dependent index: every update waits for the previous store to the
same small array, about 10 cycles per neighbour. Instead, each neighbour adds $v$ to its own
accumulator and an exact $0.0$ to the other three:

```rust
w[0] += if sk == 0 { v } else { 0.0 };   // ... for the 4 sectors
```

$x + 0.0 = x$ exactly, so every sum and its order are unchanged and the result is bit-identical
(tested against the reference per-centre kernel). The IDW alone, 2048²:

| | single | cpu |
|---|---|---|
| first version (32-byte `Narrowed` reads, indexed store) | 1.62 s | 180 ms |
| compact layout only (`f64` + `u8` arrays, kernel row slices) | 1.48 s | 171 ms |
| + independent accumulators | **0.77 s** | **115 ms** |

The compact structure-of-arrays layout alone gave only 9 %: memory was not the bottleneck,
the store dependency was.

## 13. Separable exact max map

$\mathrm{Max}_c$ (eq. 11) is an $N \times N$ sliding maximum over the coarse magnitudes. It is
computed for the whole map as a row pass and a column pass of width $2e + 1$, clipped to the map
(the valid-neighbours rule): $2(2e + 1) = 22$ comparisons per centre instead of 121. A maximum
does not round, so this is exact.

## 14. Centre exclusion without a branch

Eq. 10 is undefined at the centre ($1/0$), and the centre must not vote for its own direction.
The IDW table is the $C_{ck}$ table with the $r^2 = 0$ entry set to $0$, so the centre drops out
of the weighted sum without a position test in the inner loop. It still counts in
$\mathrm{Max}_c$, as in the paper.

## 15. Burn IDW by shifted slices (Burn backend removed)

The first Burn version gathered each centre's neighbourhood with `unfold4d`. Burn implements it as
a dense convolution with $N^2 = 121$ one-hot output channels, about $121 \cdot 121$
multiply-adds per pixel, just to copy neighbours. The current version zero-pads the $h$ and
sector maps once, makes the 4 maps $h_k [s_k = s]$ once, and for each of the 120 non-centre
offsets adds a **shifted slice** times the vote mask
$c_{ck}\,[h_k > 0.3\,\mathrm{Max}_c]$ to the 4 accumulators. $\mathrm{Max}_c$ is one
`max_pool2d`. End to end, Burn went from 3.74 s to 0.885 s at 2048².

Zero padding implements the valid-neighbours rule for free: magnitudes are $\ge 0$, so a padded
$0$ neither raises $\mathrm{Max}_c$ nor votes.

## 16. Coarse map kept on the device

The GPU path keeps the coarse map ($\hat s$, $h$, $h_\Omega^2$) on the device between the coarse
step, the IDW and the selection. The native kernel runs three passes per band (`phasor`,
`coarse_step`, `refine_select`); a band of $h$ output rows holds $h + 2e$ coarse rows and
$h + 4e$ input rows, clipped at the map, so every band sees exactly the neighbours of a
whole-image run (`bands_are_seamless`).

---

## 17. Noise tables instead of per-pixel integration

The R reference filter finds $\psi_\xi$ by a linear search and computes $\bar\psi_v$, $\sigma_v^2$ with
two numerical integrals **for every pixel**; the "Fast noise reduction" paper names numerical
integration as its main bottleneck. These quantities depend only on $\vert\rho\vert$ (for a given
model, $L$, $\xi$), so `NoiseTable` solves them once on a 256-interval grid uniform in the
coherence angle ($\vert\rho\vert = \sin\varphi$) and interpolates with a monotone cubic: an $O(1)$
lookup, 27 ns per pixel instead of 159 µs (root + integrals with the same Gauss–Kronrod
quadrature). Details and the model comparison: [`noise_models.md`](noise_models.md).

Two things that did not work in the first versions of the grid: $\vert\rho\vert = \rho_{max}\sin(\frac{\pi}{2}\frac{i}{n})$
is flat at its last node, so $\psi_\xi$ bent sharply there ($4\cdot10^{-6}$ rad error); and the
classic PCHIP harmonic-mean slopes are only first order. Uniform-angle grid + central slopes
with the Fritsch–Carlson limiter + 2 extra nodes beyond each end fixed both.

## 18. Lee pdf via the connection formula

For $\beta^2 \ge \frac12$ and in the tail the ${}_2F_1$ is evaluated after Gauss's connection formula,
which for this pdf turns the two large terms of the direct form into one exact term
(`noise_models.md`): no overflow for any $L$ (the paper's R version failed above $L = 171$), no
cancellation in the tail, $O(L)$ series terms. With the $L$-only constants precomputed and the
series summed multiplicatively (instead of in log scale), the Lee pdf costs 105–355 µs per 1000
points; the same precomputation made Gierull's 2–8× faster than its first version.

## 19. Revised centre: which sorter

Step 3 sorts the $n = K^2$ unwrapped phases of each window, but only needs ranks $t+1$ and
$n-t$ and the sum between them. Five interchangeable sorters (a template parameter, so no
runtime dispatch) were measured on the whole revision of a 1024² image, one thread:

| sorter | 3×3 | 5×5 | 7×7 | 9×9 | 11×11 |
|---|---|---|---|---|---|
| Rust `sort` (default, stable) | 66.0 ms | 172.6 | 503.7 | 700.8 | 1110.6 |
| `sort_unstable` | 64.6 | 155.9 | 345.0 | 618.7 | 978.5 |
| insertion | 74.0 | 224.2 | 588.8 | 1241.1 | 2265.9 |
| Batcher network (compile-time, branchless) | **56.3** | **109.2** | **254.7** | 533.1 | 754.4 |
| two quickselects + sum ($O(n)$) | 80.9 | 208.3 | 317.1 | **414.9** | **540.8** |
| rayon, Batcher network | 8.6 | **16.8** | **39.1** | **82.1** | **118.6** |
| rayon, Rust `sort` | 8.5 | 24.5 | 66.2 | 95.3 | 147.5 |

- **Default:** network up to 7×7 (`DefaultSorter`), selection from 9×9 (Python `sorter="auto"`).
- **Rayon:** only the network and `sort` were measured. The network is also fastest there from
  5×5 up; at 3×3 the two are equal.
- **Isolated sort:** measured per window in isolation, the ranking at $n = 9$ differs (insertion
  and `sort` faster than the network), so the defaults follow the full-kernel numbers.

### Visual check and how often the centre is revised

`scripts/revise_check.py` writes the maps of revised centres to `docs/revise/`. Revised centres
are spread evenly over noisy areas, smooth coherent patches are left alone, and there are no
seams or fringe-edge artefacts.

The share of revised centres has a closed form in two limits. It depends on the noise, because
the window is unwrapped **around the centre**:

| input | 3×3 measured | 3×3 theory | 5×5 measured | 5×5 theory |
|---|---|---|---|---|
| i.i.d. Gaussian phase noise, $\sigma = 0.5$ | 44.4 % | $2t/n = 4/9 = 44.4$ % | 48.1 % | $12/25 = 48.0$ % |
| uniform phase (no coherence) | 7.05 % | $2P(B \le t-1) = 7.03$ % | 0.65 % | 0.66 % |
| linear ramp, no noise | 0 | 0 | 0 | 0 |
| `phi_raster_noisy` (128²) | 39.8 % | | 39.5 % | |
| `swiss_alps`, 512² crop (rows 4000–4511, cols 5000–5511) | 37.8 % | | 41.1 % | |

- **Moderate noise** (spread well below $\pi$): unwrapping changes nothing, so the centre's rank
  among the $n$ values is uniform, and it falls in the trimmed tails with probability $2t/n$.
- **Uniform phase:** each neighbour lands below the centre with probability $\frac12$, so the
  rank is $1 + B$, $B \sim \mathrm{Bin}(n - 1, \frac12)$, which is concentrated at the median.
  Pure noise is therefore rarely revised: 7 % for 3×3, under 1 % for 5×5.
- **Real data:** the two images sit near the moderate-noise value. In `swiss_alps` the 3×3 share
  barely depends on the coherence map (38.6 % at coherence 0–0.2, 34.9 % at 0.8–1).

So the rule is a robust local smoother for moderate noise (median change of a revised centre
0.3–0.5 rad), not a detector of rare corrupted pixels.

## 20. MMSE stage (sigma range + eqs. 6–7)

`lib/src/model/mmse.rs`, measured in `filter_validation.md` → Speed.

- **One branch-free pass per centre:** the sigma-range test becomes a $0/1$ factor on the
  accumulators $n$, $\sum d$, $\sum d^2$ (and $\sum e^{j\psi}$ for variant C), so the loop over the
  window's point list does not depend on the data. Variance in the same pass
  ($\frac1n\sum d^2 - \bar d^2$; $\vert d \vert \le \pi$, so no cancellation problem at these sizes).
- **Phasors computed once and shared:** the pipeline computes $e^{j\psi}$ once; the coarse step,
  the IDW, the selection and the MMSE (for $\varphi\_0$ and the complex mean) all read it.
  $\varphi\_0$ costs 9 additions and one `atan2` per centre, no trigonometry per neighbour.
- **The variant is a const generic of the kernel** (`kernel::<W, COMPLEX>`), dispatched once per
  centre, so variants without the phasor sum do not pay for it.
- **The revision is skipped when unused:** variants B and C never read $\tilde\psi\_c$ unless eq. 6
  is given it, which saves the 3×3 sort pass (about 8 ms rayon / 60 ms single at 1024²).
- **One table lookup per centre** for $(\psi\_\xi, \sigma\_v^2)$ (`NoiseStats`, built once per image).

Cost: the full filter is about 1.35× the window selection alone (vieira 11×11, rayon,
1024²: 75 → 102 ms).

## 21. Full filter on the GPU (native WGSL)

`lib/src/gpu/mmse.wgsl`, `gpu::lee2020_filter_gpu`; details in the `gpu` module docs (The MMSE pass).

- **One extra pass, no extra transfer:** after `refine_select`, an `mmse` pass per centre reads the
  selection record and the phasors already on the device and writes 16 bytes
  ($\hat\psi\_x, b, \vert\rho\vert, n$). Only that is read back, instead of the 28-byte selection
  record, so the full filter is **no slower than the selection alone**: 2048², vieira 9×9,
  67 ms vs 71 ms (same session), 5.5× the rayon CPU filter (373 ms). 1024²: 16.8 ms vs 93 ms.
- **No absolute phase on the device:** every angle is $\arg(u\_k \bar A)$ relative to the anchor
  phasor, which is exactly the CPU's wrapped difference; no $\psi$ buffer, no `atan2` per pixel
  for $\psi$, one `atan2` per kept pixel.
- **Revision by rank counting** instead of a sorting network: $O(n^2)$ comparisons (81 for 3×3),
  no data-dependent swaps; $K$ is compiled into the shader (one pipeline per $K$, built on first
  use) so the rank array has a fixed size.
- **Noise table on the device:** the CPU's 4 Hermite arrays as $f\_{32}$, same index map.
- **Pitfall:** $\arg(u\_c \bar u\_c) \ne 0$ after `fma` contraction ($\pm 10^{-8}$); it flipped the
  rank test at 11 % of the centres until $d\_c$ was pinned to $0$.

Agreement: median $\vert\Delta\hat\psi\vert \approx 6 \times 10^{-8}$ rad; 0 centres off by
$> 10^{-3}$ rad on the test images (all variants, centre values, window sets, revision sides),
16 of 4.2 M on a 2048² image.

| lee2020_filter, Criterion | 1024² | 2048² |
|---|---|---|
| vieira 9×9 C, cpu (rayon) | 93.1 ms | 373 ms |
| vieira 9×9 C, gpu | **16.8 ms** | **67.3 ms** |
| vieira 11×11 C, gpu | 18.4 ms | 73.6 ms |
| vieira 11×11 A (with revision), gpu | 18.3 ms | 74.1 ms |

The CPU rows of this run were about 10 % slower than the earlier run in
`filter_validation.md` (85.3 / 332 ms) with no CPU code changed: machine noise.

## 22. GPU host side: async core, buffer pool, planar output

`lib/src/gpu/mod.rs`. At 2048², vieira 9×9 adaptive, one call took 74.9 ms (Criterion).
Per-phase timers (feature `progress`, example `app/examples/gpu_profile.rs`), taken after the
buffer pool (2) was in, split the remaining 54.5 ms into 39 ms waiting for the GPU (upload +
4 passes), 12–13 ms decoding the readback, 3 ms encoding and 0.1 ms host preparation; the pool
itself removed about 20 ms of per-call buffer creation and wgpu zero-initialisation. Mapping the
readback costs nothing (0.25 µs); the decode was dominated by first-touch page faults on the
168 MB `Array2<Filtered>` (40 B per centre), so decoding it in parallel did not help (tried:
12.2 → 12.6 ms).

1. **Async core:** the band loop awaits the readback's `map_async`; natively the device is polled
   for that one submission (`PollType::Wait { submission_index }`). This is what WebGPU needs
   (no blocking in a browser), and natively it costs nothing: 67.5 ms before and after.
2. **Buffer pool** (`Gpu::take` / `give`): the per-band buffers ($z$, $e^{j\psi}$, coarse map,
   selection, MMSE output, coherence, staging) go back to a pool in the `Gpu` after a call and the
   next call takes the smallest that fits (bound with its exact size). Saves the allocations and
   wgpu's zero-fill of fresh buffers. Concurrent calls never share a buffer (taken out of the
   pool). `Gpu::release_buffers` frees them. First call unchanged, then:

   | lee2020_filter gpu, 2048², Criterion | before | pool |
   |---|---|---|
   | vieira 9×9 adaptive | 74.9 ms | **56.5 ms** (−25 %) |
   | vieira 9×9 fixed $w = 3$ | 68.2 ms | **49.8 ms** (−27 %) |
   | vieira 9×9 C | 67.5 ms | **48.0 ms** (−29 %) |

3. **Planar output** (`lee2020_filter_gpu_planes`, `FilteredPlanes`, `Outputs`): the `mmse` pass
   writes one plane per field ($\hat\psi\_x$, $b$, $\vert\rho\vert$, count | width) instead of a
   16-byte record, so neighbouring invocations write neighbouring words and the host receives
   columns, with no per-centre struct. `Outputs::PhaseOnly` writes and reads back only
   $\hat\psi\_x$ (4 B per centre). The Python binding and the wasm crate use the planes;
   `lee2020_filter_gpu` still returns records (built from the planes).

   | 2048², vieira 9×9 adaptive, best of 6 (`gpu_profile`) | end to end |
   |---|---|
   | records (`Array2<Filtered>`) | 56.7 ms |
   | planes, all fields | **45.0 ms** |
   | planes, phase only | **41.9 ms** |

What remains is the GPU itself (about 39 ms: upload and the 4 passes), see §23.

## 23. GPU kernels: measured per pass, then specialised

GPU timestamps per pass (feature `progress`: `Features::TIMESTAMP_QUERY` when the adapter has it,
printed per band), 2048², vieira 9×9 adaptive, local coherence, Apple M3 Pro:

| pass | before | after | what changed |
|---|---|---|---|
| `phasor` | 0.5 ms | 0.5 ms | |
| `coarse_step` | 13.1 ms | **1.4 ms** | named accumulators (13.1 → 7.0), then atoms compiled in (7.0 → 1.4) |
| `max_rows` (new) + `refine_select` | 9.4 ms | **0.7 + 4.2 ms** | separable $\mathrm{Max}\_c$ (9.4 → 0.7 + 6.4), then interior IDW unrolled (6.4 → 4.2) |
| `fringe_rows` (new) + `mmse` | 13.4 ms | **0.9 + 5.0 ms** | separable $\hat k$ (13.4 → 0.9 + 7.2), then revision by sorting network (2.6 → 0.4 ms of it) |
| **sum of the passes** | **36.4 ms** | **12.8 ms** | |

1. **No private arrays indexed by a variable.** `coarse_step` accumulated the 4 sector sums in
   `array<vec2<f32>, 4>` indexed by the loop counter; the shader compiler keeps such arrays in
   memory, not registers. Four named accumulators: 13.1 → 7.0 ms, same additions in the same order.
2. **Window set compiled into the shader** (`gpu::set_pipelines`, cached per window set): the
   host splices into `select.wgsl`
   - the coarse step's atom sums as straight-line code with constant offsets (`coarse_atoms`), no
     loads of `atom_start` / `atoms` per point: 7.0 → 1.4 ms;
   - for interior centres (all but a border of $e$), the IDW neighbours with constant offsets and
     weights (`refine_idw`, bit-exact `bitcast` literals, centre skipped): 6.4 → 4.2 ms.

   The order of the additions is the generic loop's, so the results are identical (all GPU
   tests unchanged).
3. **Separable $\mathrm{Max}\_c$** (`max_rows`, as `refine::max_map` on the CPU): row maxima per coarse
   row, then $2e + 1$ reads per centre instead of $(2e + 1)^2$ records. Exact (max does not round).
4. **Separable fringe rate** (`fringe_rows`, as `fringe::fringe_map`): row sums of the neighbour
   products per input row and centre column, then $4e + 1$ reads per centre instead of
   $3(2e + 1)^2 = 243$. The adaptive width now costs about 1.6 ms on the GPU (was 7 ms). Different
   summation order than before, still checked against the CPU (`adaptive_width_matches_cpu`).
5. **Revision by a sorting network** for $K = 3, 5$ (`revise_network`): the $K^2$ differences in
   named variables and the CPU's Batcher comparators (`revise::batcher`) as `min` / `max` pairs,
   generated into the shader. The rank counting over `array<f32, 9>` (same register problem as 1)
   cost 2.6 ms; now 0.4 ms. $K \ge 7$ keeps rank counting.

Not kept: a 16×16 **workgroup tile** of $e^{j\psi}$ for `coarse_step` (13.1 → 13.4 ms, the caches
already serve the shared reads), and **named sums** for the IDW's $W\_s$ (9.4 → 9.9 ms, that array
was not the problem).

**Criterion after §22–23** (idle, 2026-12-21; full output, so it includes building the
`Array2<Filtered>` records from the planes, which phase-only callers skip):

| 2048² | before §22 | after §22–23 | CPU (rayon), same run |
|---|---|---|---|
| `lee2020_filter` vieira 9×9 adaptive, gpu | 74.9 ms | **33.6 ms** | 401 ms |
| `lee2020_filter` vieira 9×9 fixed $w = 3$, gpu | 68.2 ms | **32.3 ms** | |
| `lee2020_filter` vieira 9×9 C, gpu | 67.5 ms | **31.1 ms** | 361 ms |
| `lee2020_filter` vieira 11×11 C, gpu | 73.6 ms | **34.0 ms** | 440 ms |
| `lee2020_filter` lee C, gpu | | **33.0 ms** | 389 ms |
| `sar_filter` vieira 9×9 (selection only), gpu | 69.6 ms¹ | **27.4 ms** | 229 ms |
| `sar_filter` vieira 11×11, gpu | 75.9 ms¹ | **30.0 ms** | 339 ms |

¹ Derived from Criterion's change against its previous saved run of the same benchmark (−60.7 %,
−60.4 %); the other "before" values are from §21–22.

At 1024²: adaptive gpu 9.9 ms, C gpu 7.7 ms, adaptive cpu 104 ms. The full filter on the GPU is
now 11–13× the rayon CPU (was 5.5×).

## 24. GPU, second round: strips compiled in, band overlap, packed record

> **Revised in §27:** items 1 and 2 (the generated strip switches for `refine_select` and the
> adaptive MMSE) are faster on these synthetic fringes but 2–2.5× slower on real interferograms,
> and were reverted. Items 3 and 4 and the fixed-width MMSE switch are kept.

Same profile as §23 (2048², vieira 9×9 adaptive, local coherence, phase only, Apple M3 Pro, end
to end from the host's point of view, best of several runs):

| step | `refine_select` | `mmse` | end to end |
|---|---|---|---|
| after §23 | 4.23 ms | 4.97 ms | 18.0 ms |
| strips of `refine_select` compiled in | **3.74 ms** | | 17.5 ms |
| `mmse` strips compiled in (nested `switch`) | | **4.20 ms** | 16.9 ms |
| bands overlapped | | | **13.7–14.2 ms** |
| packed selection record (16 B) | | | neutral |

At 1024² the end-to-end time went from 5.6 to 4.2 ms, and at 4096² from 66.7 to 52.8 ms.

1. **`refine_select` strips** (`gpu::refine_strips`): the strip sum of $q^\*$ becomes a
   `switch q { case … }` whose cases add the strip's points at constant offsets, spliced between
   `// BEGIN strip` / `// END strip` of `select.wgsl`. The summation order is the list's, so
   results are identical.
2. **`mmse` strips** (`gpu::mmse_points`): the window loop calls `acc_point` per point. With one
   width, a `switch` over the selected window. With the adaptive width, the strips of one window
   are nested in the width (strip $l$ is contained in strip $l + 1$, pinned by the test
   `strips_are_nested_in_the_width`), so the generated code is a `switch` over the window whose
   case adds the narrowest strip, then `if (wi >= l)` the points of each wider level. Neighbouring
   threads usually pick the same window and diverge only at the level tests. If the strips of a
   set are not nested, the generic loop is kept (`None`). Pipelines are cached per window set and
   revision size.
3. **Band overlap** (`gpu::bands`, `Pending::finish`): band $i + 1$ is encoded and submitted
   before the readback of band $i$ is awaited, so the host's upload and decode run while the GPU
   computes. The full filter now splits the image into bands of at most `OVERLAP_ROWS = 512` output
   rows (native). On wasm one band is kept (`usize::MAX`): WebGPU's map latency in Deno is about
   13 ms per map, so more bands cost more than they hide.
4. **Packed selection record:** `Out` went from 28 to 16 bytes (`win` packs sector, $q_0$, the
   selected window and $q^\*$ into one `u32`; `Lists::new` asserts $m < 256$). For the full filter
   the record stays on the device between `refine_select` and `mmse`; `sar_filter_gpu` reads it
   back and decodes it. Within noise on both paths; kept because it shrinks that buffer and the
   selection readback by 43 %.

Not kept:

- **One flat `switch` over all 176 adaptive strips** in `mmse`: 4.97 → 6.42 ms. Neighbouring
  threads pick different widths, so the cases run one after another.
- **Overlap for the selection only** (`sar_filter_gpu`): 27.3 ms with one band, 29.5 ms with
  overlap; it keeps one band.
- **`f16` upload of $z$:** measured as an upper bound first, by uploading half the bytes without
  converting: 13.8 → 13.3 ms. That does not pay for the conversion and the accuracy loss, so it was
  not implemented.

## 25. CPU kernels: precomputed offsets, IDW lanes, 25-comparator network

Per stage, 2048², vieira 9×9 adaptive, rayon on all cores, best of 5
(`cargo run --release -p app --example cpu_profile`):

| stage | before | after | change |
|---|---|---|---|
| phase $\psi = \arg z$ | 2.2 ms | 2.2 ms | |
| phasors $e^{j\psi}$ | 4.3 ms | 4.3 ms | |
| revision 3×3 | 29.3 ms | **25.1 ms** | 25-comparator network |
| coarse step | 99 ms | **57.5 ms** | atom offsets, unchecked reads |
| IDW | 85 ms | **58.3 ms** | copy-free coarse map, 3 centres per lane group |
| selection | 32 ms | **25 ms** | window offsets, unchecked reads |
| MMSE (incl. fringe map ≈ 30 ms) | 143 ms | **118 ms** | strip offsets, unchecked reads |
| **sum** | **396 ms** | **293 ms** | −26 % |

All results are bit-identical to before (same additions in the same order); every change has a
test against the per-centre reference.

1. **Precomputed linear offsets** (`mmse::Offsets`, `coarse::AtomOffsets`, `select::WinOffsets`):
   each point $(\Delta y, \Delta x)$ of a window is stored once as
   $\Delta y\, s\_0 + \Delta x\, s\_1$ for the array's strides $s\_0, s\_1$, and the interior kernels
   read through `*p.offset(o)` with no per-point index arithmetic or bounds check. The window's
   bounds are checked once per centre. Border centres keep the checked path.
2. **IDW lanes** (`refine::refine_soa_lanes::<W, L>`): $L$ neighbouring centres share each
   neighbour load. Measured over $L$: 1: 84.6, 2: 66.9, **3: 58.3**, 4: 76.9, 5: 76.7, 6: 77.4,
   8: 77.7 ms. Why 4 and more are slower was not investigated. The coarse map is read through
   `as_standard_layout()` (a view when already contiguous; before, `into_owned()` copied 134 MB per
   call).
3. **25-comparator 9-input network** (`revise::NET9`, Knuth / Dobbelaere) instead of Batcher's
   28 for the 3×3 revision; `revise::network(n)` returns it for $n = 9$ and is shared with the
   generated GPU shader.

**Criterion after §24–25** (idle, 2026-12-21, 2048², full output; "before" is the §22–23
table above):

| 2048² | gpu before | **gpu after** | cpu (rayon) before | **cpu after** |
|---|---|---|---|---|
| `lee2020_filter` vieira 9×9 adaptive | 33.6 ms | **30.9 ms** | 401 ms | **293 ms** |
| `lee2020_filter` vieira 9×9 fixed $w = 3$ | 32.3 ms | **28.6 ms** | | |
| `lee2020_filter` vieira 9×9 C | 31.1 ms | **27.2 ms** | 361 ms | **272 ms** |
| `lee2020_filter` vieira 11×11 C | 34.0 ms | **29.3 ms** | 440 ms | **340 ms** |
| `lee2020_filter` lee C | 33.0 ms | **28.2 ms** | 389 ms | **332 ms** |
| `sar_filter` vieira 9×9 (selection only) | 27.4 ms | **27.1 ms** | 229 ms | **149 ms** |
| `sar_filter` vieira 11×11 | 30.0 ms | **29.5 ms** | 339 ms | **212 ms** |

The selection-only GPU path keeps one band and gains nothing from §24 (within noise). The full
filter on the GPU is now 9.5–12× the rayon CPU.

## 26. WebAssembly binding (`binds/wasm`)

Measured on the same Mac; details and the test setup in `binds/wasm/README.md`.

- **Noise table cached per number of looks** (thread-local in the binding): building the
  $(\psi\_\xi, \sigma\_v^2)$ table took about 70 ms and was paid on every call. With the cache,
  WebGPU in Deno went from 86 to 18 ms at 512² and from 174 to 103 ms at 2048².
- **One GPU band on wasm** (`OVERLAP_ROWS`, 24): in Deno each awaited readback resolves only at
  the next poll (about 13 ms), so the overlap of 24 costs more than it hides there: 103 ms with
  4 bands, 58 ms with 1 at 2048². Not measured in a browser.
- **Threads:** `pkg-threads/` (rayon on Web Workers) needed explicit shared-memory linker flags
  and a patched worker import (`build.sh`). It must be called from a worker.

| 2048², 9×9 adaptive | time |
|---|---|
| wasm CPU, 1 thread (Firefox) | 2568 ms |
| wasm CPU, 11 threads (Firefox) | 445 ms |
| WebGPU in Deno, all outputs / phase only | 54.8 / 38.3 ms |
| native, for comparison: rayon / GPU phase only | 293 ms / 15.3 ms |

## 27. Real interferograms: divergence decides, not the synthetic benchmark

Measured with `app/examples/real_data.rs` (data exported by `scripts/real_data_bench.py prep`),
vieira 9×9 adaptive, library defaults, Apple M3 Pro. Two real interferograms:

- **swiss_alps** (`inputs/swiss_alps.h5`, NISAR RIFG): 9120×10547 (96.2 Mpx), $L = 30$,
  coherence raster mean 0.51;
- **Sentinel-1 Alps** (COMET-LiCSAR frame `066D_04410_131313`, 12 August → 24 August 2023,
  the *unfiltered* wrapped phase `geo.diff_unfiltered_pha.tif` + `geo.cc.tif`): 2688×3888
  (10.5 Mpx, 32 % outside the swath), $L = 80$ (LiCSAR's 20×4 multilook), coherence mean 0.28.

The first run on real data was 3–4× slower than on the synthetic fringes of §22–24 at the
same size (2048²: 44.6–49.2 ms vs 13.8 ms). GPU timestamps put about 9 ms per 512-row band in
the `mmse` pass, against about 1 ms on synthetic data. On a real interferogram neighbouring
centres choose different windows ($q^\*$, $\Omega$) and different adaptive widths, so the
generated `switch` statements of §24 diverge, and a GPU runs divergent cases one after the other.
On smooth synthetic fringes neighbours agree, which is why §24 measured a gain.

| GPU, phase only, coherence raster | §24 (switches) | MMSE generic loop | **both generic loops** |
|---|---|---|---|
| Sentinel-1, 2048² crop | 44.6 ms | 21.1 ms | **20.1 ms** |
| swiss_alps, 2048² crop | 49.2 ms | 21.5 ms | **20.6 ms** |
| swiss_alps, 4096² crop | | 79.1–80.0 ms | **76.7 ms** |
| swiss_alps, full 96 Mpx | 1141 ms | 447–448 ms | **426 ms** |
| synthetic fringes, 2048² | 13.8 ms | | 15.3 ms |

- **Kept:** the adaptive width (the default) uses the generic MMSE loop over the offset list,
  and `refine_select` the generic strip loop. A fixed width keeps its generated switch:
  on the Sentinel-1 crop it is faster than the loop (35.5 vs 44.6 ms).
- **Lesson:** a GPU kernel optimisation that changes control flow must be measured on real data;
  the synthetic benchmark has no divergence.

Final numbers (warm, best of 5; "cold" is the first call, with device and pipeline creation):

| image | phase only, raster | all outputs, raster | phase only, local $\vert\rho\vert$ | cold (first call) | rayon CPU, all outputs |
|---|---|---|---|---|---|
| Sentinel-1, 2048² crop | 20.1 ms | 24.0 ms | 17.9 ms | 49 ms | 331 ms |
| Sentinel-1, full 10.5 Mpx | 45.9 ms | 51.7 ms | 40.8 ms | | |
| swiss_alps, 2048² crop | 20.6 ms | 24.2 ms | 17.6 ms | 60 ms | |
| swiss_alps, 4096² crop | 76.7 ms | 84.7 ms | 66.4 ms | | 1347 ms |
| swiss_alps, full 96.2 Mpx | 426 ms (226 Mpx/s) | 506 ms | 356 ms (270 Mpx/s) | | |

From Python (`scripts/real_data_bench.py python`, `filter.lee2020_filter(device="gpu")`, all
outputs as NumPy arrays): Sentinel-1 full scene 81 ms with the raster, 56 ms local; swiss_alps
full 900 ms / 558 ms. The difference to the native numbers is the binding's conversions (the
coherence raster as $f\_{64}$, four output arrays), not GPU time.

The coherence raster costs about 3 ms per 4 Mpx over the local estimate: it is converted from
$f\_{64}$ and uploaded with the image. On the GPU the full filter runs 16–18× faster than
the rayon CPU on real data.

## 28. Finer noise table

*Superseded as the default by the Chebyshev table of §31; PCHIP is now deprecated.*

The table's size $n$ is now a setting (`NoiseConfig::table_size`, Python `table_size=`, WASM
`tableSize`). By default it is 1024, and 256 (`table::GPU_F32_N`) when the table feeds the
plain $f_{32}$ GPU, whose own rounding (about $6 \cdot 10^{-8}$) would hide the finer grid.

Measuring the error on dense samples inside each interval, rather than at interval midpoints,
showed that the central second-order slopes gave an $O(h^3)$ error (it vanishes at midpoints,
so the first tests missed it). Fourth-order central slopes, with the same Fritsch–Carlson
limiter and second-order slopes at the two ends, give $O(h^4)$:

| $n$ | $\psi_\xi$ (rad) | $\sigma_v^2$ (rel.) | build ($L = 1$ / 4 / 16) |
|---|---|---|---|
| 256 | $5.5 \cdot 10^{-8}$ | $3.7 \cdot 10^{-8}$ | 5.7 / 6.9 / 11.1 ms |
| 1024 | $2.1 \cdot 10^{-10}$ | $1.6 \cdot 10^{-10}$ | 19.4 / 27.1 / 35.8 ms |
| 4096 | $8.7 \cdot 10^{-13}$ | $2.4 \cdot 10^{-12}$ | 78.4 / 104 / 143 ms |

## 29. Double-$f_{32}$ GPU arithmetic

Each value on the GPU can be carried as an unevaluated pair $x_h + x_l$ of $f_{32}$ ("df64",
about 48 significant bits), on TwoSum / TwoProd. The design (fast-math guard, self-test,
absolute df64 phases) is in the `gpu` module docs, *Precision*; the cost per architecture is
in [`precision.md`](precision.md). Three modes, chosen per context or per call:

| 2048², phase only, M3 Pro (Metal) | f32 | df64-sums | **df64 (default)** |
|---|---|---|---|
| end to end | 26.2 ms | 60.1 ms | 87.0 ms |
| median $\vert\Delta\hat\psi\vert$ vs CPU | $6.7 \cdot 10^{-8}$ | $2.4 \cdot 10^{-8}$ | $2.7 \cdot 10^{-15}$ |
| centres off by $\gt 10^{-3}$ rad | 13 | 9 | 0 |

Per pass (`gpu_profile`, `PRECISION=`): the coarse atom sums are about 10× their $f_{32}$
time, `refine_select` and `mmse` 4–5×. In `df64` the CPU's $\arg z$ became the limit, so the
CPU now computes $\arg z$, $\cos$ and $\sin$ in $f_{64}$ for $f_{32}$ input as well (before, an
$f_{32}$ `atan2` capped the agreement at $1.6 \cdot 10^{-8}$).

## 30. GPU switches for the leave-one-out ablation (feature `ablation`, 2026-12-23)

`gpu::ablation::GpuAblation` (cargo feature `ablation`, off by default; normal builds compile as
before) puts back, one bit each, the form an optimization replaced, in both the $f_{32}$ and the
df64 shaders. `Gpu::set_ablation` selects them; the bits are part of every pipeline cache key. The
test `ablation_switches_keep_the_result` checks that each switch reproduces the final output
(bit-identical, except the switches that change summation order: G3, G23a in df64, G23c).

Measured with `experiments/gpu_ablation` on 20 LiCSAR Sentinel-1 crops of 2048² (10 flat,
10 mountainous; vieira 11×11, phase only, Apple M3 Pro). Cost = $t_\text{without}/t_\text{final}$,
geometric mean over the scenes [smallest, largest scene]:

| id | switched off = | f32 | df64 | precision (worst scene) |
|---|---|---|---|---|
| G3 | phasors computed on the host, uploaded | 1.11 [1.09, 1.28] | 1.77 [1.63, 1.94] | df64 $2 \cdot 10^{-12}$; f32: +220 centres off df64 (near-tie flips, below) |
| G16 | coarse map read back and uploaded again | 1.42 [1.39, 1.52] | 1.30 [1.27, 1.34] | bit-identical |
| G23a | generic loop over the atom lists | 1.17 [1.15, 1.20] | 1.05 [1.02, 1.05] | f32 bit-identical; df64 $1.3 \cdot 10^{-13}$ |
| G23c | rank counting instead of the network | 1.09 [1.08, 1.11] | 1.07 [1.07, 1.08] | $4.8 \cdot 10^{-7}$ / $2.8 \cdot 10^{-14}$ |
| G13 | direct N×N max in `refine_select` | 1.07 [1.06, 1.09] | 1.06 [1.04, 1.07] | bit-identical |
| G22a | fresh buffers every call | 1.06 [1.04, 1.15] | 1.05 [1.03, 1.06] | bit-identical |
| G23b | IDW loop over the table | 1.06 [1.04, 1.08] | **0.97** [0.95, 0.98] | f32: −4 centres off df64 |
| G24b | each band read back before the next | 1.05 [1.04, 1.08] | 1.05 [1.03, 1.09] | bit-identical |
| G24a | generic MMSE window loop | **0.45** [0.42, 0.54] | n/a | bit-identical |

- **G24a is a regression on real data:** the $f_{32}$ filter is 2.2× faster *without* the
  compiled MMSE strips on every scene. The `switch first` over the window's first strip diverges
  when neighbouring threads select different windows, the same effect that made §27 revert the
  other strip switches; on the synthetic fringes of §24 it was a gain. Candidate for removal.
- **G23b in df64** is 3 % slower than the table loop.
- **The $f_{32}$ precision costs are selection flips, not rounding** (`gpu_ablation --equiv-only`,
  `src/bin/g3_flips.rs`). Where the candidate windows are almost equally homogeneous (coherent,
  smooth phase: Western Siberia, median local coherence 0.96), their $h$ differ below $f_{32}$
  resolution and the last bit of the input decides the winner. The final $f_{32}$ filter already puts
  73 368 of 83 M centres (0.09 %) more than $10^{-3}$ rad from the df64 result; most flips move
  0.05 rad, the few at phase steps (neighbour step ≈ 2.8 rad) up to 1.9 rad. Device phasors (G3)
  add 220 such centres over the 20 scenes (host $f_{32}$ phasors are within 1.5 ulp); the unrolled
  IDW (G23b) removes 4. df64 keeps every switch at $\le 2 \cdot 10^{-12}$ rad and has none.

## 31. f64-accurate noise tables, precomputed for common $L$ (2026-12-24)

The PCHIP table (§28) was 6000× cheaper than solving per pixel but less precise:
$2 \cdot 10^{-10}$ rad at $n = 1024$, against a direct solve that was itself only good to
$\approx 10^{-13}$. Three changes now make the default table as accurate as an $f_{64}$ solve.

**1. The direct solve itself.** The fourth difference of $\psi_\xi(\rho)$ at step $10^{-5}$
(`solve_smoothness`) measures the point-to-point noise. At $L = 128$ it was $3 \cdot 10^{-13}$, and
tightening the quadrature from $10^{-12}$ to $10^{-15}$ changed nothing, at 100× the cost: the
quadrature agreed with a uniform 2048-panel rule to $10^{-15}$. The noise came from the **pdf's
rounding**, found by comparing against 40-digit mpmath. Each fix removed one source:

| change | $\Delta^4\psi_\xi/\psi_\xi$, $L = 128$ |
|---|---|
| before | $2 \cdot 10^{-14}$ – $3 \cdot 10^{-13}$ |
| roots and moments relative to the computed total mass (cancels any $\psi$-independent factor error) | $\le 1.5 \cdot 10^{-13}$ |
| $w = (1-\vert\rho\vert^2)(1+q)$, so that $L\ln(1-\vert\rho\vert^2)$ ($\approx -500$) cancels analytically in the dominant term | $\le 7.5 \cdot 10^{-14}$ |
| connection form where the direct form adds two logs of size $\approx 90$ | $\le 5.4 \cdot 10^{-14}$ |
| mass from the even part $B\,{}_2F_1(L,1;\frac12;\beta^2)$ (the $\beta < 0$ tail cancels pointwise) | bias $2.4 \cdot 10^{-15}$ left |
| $\ln(1-\vert\rho\vert^2)$ from an exact $\vert\rho\vert^2 = h + l$ (Dekker), $\ln\Gamma(L+\frac12)-\ln\Gamma(L)$ by its own series | $\le 1.2 \cdot 10^{-14}$ |

At the end, $\approx 10^{-15}$ of noise is left for $L \le 128$, 20–40× less than before. Against mpmath
the pdf is within $1.5 \cdot 10^{-15}$ where it matters, $\psi_\xi$ and $\sigma_v^2$ within $10^{-14}$, and the
mass is 1 to 8 ulp (tests `lee_matches_mpmath`, `total_mass_is_one`). The same fixes make the
direct mode exact to a few ulp.

**2. Chebyshev instead of PCHIP** (`Interpolation::Chebyshev`, the default). The table holds the smooth
$O(1)$ curves $g = \psi_\xi/\sqrt{1-\vert\rho\vert^2}$ and $r = \sigma_v^2/\psi_\xi^2$ in $\varphi = \arcsin\vert\rho\vert$, with
adaptive dyadic intervals of degree 16. The steep factor $\sqrt{1-\vert\rho\vert^2}$ is recomputed from the
input at lookup. Per $L$ it uses 7–20 intervals and ≈ 120–550 solves. The error against direct
solves is $\le 5 \cdot 10^{-15}$ for $L \le 128$ and $7 \cdot 10^{-14}$ at $L = 1000$, which is the solves' own noise.
Four findings along the way:

- Uniform intervals failed at large $L$ ($5 \cdot 10^{-4}$ at $L = 1000$ with 64).
- The adaptive split must stop once the coefficient tail stops shrinking (rounding noise), or it
  runs to its depth limit.
- That plateau stop must only apply near the noise level ($< 10^{-10}$). Otherwise an interval
  not yet resolved is taken for noise: with $d = 8$, $L = 1000$ came out $10^{-2}$ off.
- **Lookup speed.** Clenshaw's recurrence is a dependency chain of $2 \times 16$ operations: 33 ns
  per lookup in-crate, and the CPU filter, which looks up twice per centre, got 7 % slower.
  Interleaving the two chains gained little. Converting each piece once to the monomial basis on
  $[-1, 1]$ (well conditioned: the coefficients fall like $4^{-k}$), evaluating by Estrin's
  scheme (5 levels), and replacing the division by a stored inverse half-width brought it to
  20 ns (PCHIP: 18 ns). The GPU uses Horner on the same coefficients (one fma per degree).

**3. Precomputed tables** (`noise::precomputed`, feature `precomputed-tables`, on by default
and in the wasm binding). The tables for Lee, $\xi = 0.9$, $L = 1..32$, 36, 40, 45, 48, 50, 60, 64, 80,
90, 100, 120 and 128 are embedded with `include_bytes!`: 160 KB, 98 KB gzipped.
`NoiseConfig::build` reads one in 35 µs instead of building it. The generator
`app/examples/noise_tables.rs` builds the file with the library's own code (`--write`) and
`--check` verifies it; all 44 tables are bit-identical to a fresh build. The test
`precomputed_matches_runtime` guards against a stale file.

Costs. Native timings are from 10 threads, with a single-threaded benchmark of the user's running
on the 11th core, so they are somewhat noisy.

| | PCHIP 1024 | Chebyshev |
|---|---|---|
| max error vs direct ($L = 4$) | $7.9 \cdot 10^{-11}$ | $5.0 \cdot 10^{-15}$ |
| build, $L = 4$, native / wasm | 35 ms / 281 ms | 8 ms / 86 ms; embedded: 0.035 ms / < 0.1 ms |
| lookup (from another crate) | 35 ns | 40 ns |
| filter 2048², CPU / GPU f32 / GPU df64 | 354 / 27.1 / 87.6 ms | 357 / 27.1 / 90.6 ms |

The wasm page cost is in [`precision.md`](precision.md#precomputed-tables-and-the-page-cost-in-webassembly).
In short, the page is ready 5 ms later (213–229 ms against 207–221 ms; well under the gate of
10 % or 100 ms), and the first filter call for an embedded $L$ is 290–720 ms faster. The tables
therefore stay in the .wasm and are not fetched lazily.

PCHIP stays available, deprecated (`Interpolation::Pchip`, `NoiseTable::build_with` with
`#[deprecated]`, a Python `DeprecationWarning`, a console warning in wasm), for benchmarks and to
reproduce earlier results. `table_size` now only applies to it, and is ignored with a warning
otherwise.

## Current timings

End to end at 2048² (Criterion), including the IDW refinement (Step 1):

| backend | Step 2 (no IDW) | Step 1, first version | Step 1, now |
|---|---|---|---|
| single | 0.971 s | 2.64 s | **1.76 s** |
| cpu (rayon) | 178 ms | 364 ms | 301 ms; **212 ms** after §25 |
| burn | 232 ms | 3.74 s | **885 ms** |
| gpu (native) | 56 ms | 75.5 ms | 75.4 ms; **27.4 ms** after §22–23 (vieira 9×9) |

From Python (2048², best of 5): gpu 0.112 s, cpu 0.355 s, single 1.89 s, burn 1.0 s.

The Burn row is historical: the backend was removed on 2026-12-21 (see below).

The IDW adds about 0.77 s single / 115 ms cpu / 19 ms native GPU.

---

## Removed: Burn backend (2026-12-21)

Burn (`conv2d` / tensor ops on wgpu, feature `burn`) was the slowest backend at every size: at
2048², 885 ms for the window selection against 75 ms for the native WGSL kernel and 301 ms for
rayon on the CPU. Its dense convolutions cannot exploit the sparse windows (§2), and it never
received the MMSE stage. It was removed with its feature flag; `parallel::gen_phase` /
`e_pow_phase` (Python `parallel=True`) now run on rayon and are bit-identical to the sequential
versions. Sections 4 and 15 are kept as a record of what was measured.

## Tried, not kept

| Idea | Result | Why |
|---|---|---|
| $\Omega$ sum moved into `narrow_down` | no measurable change | the 25 reads cost the same wherever they happen; later absorbed into the atoms (1) |
| Separable 5×5 box sum (row sums $H$, then 5 additions) | −2 % single, CPU/GPU within noise | $\Omega$ was 25 of about 300 reads; superseded by the atoms (1), which make $\Omega$ free |
| Running-sum or integral-image $\Omega$ ($O(1)$ in the window width) | not implemented | rounding drifts along the row and breaks bit-identity between paths; no gain at width 5 |
| Fused Burn stages (one upload, one `conv2d`) | ≈ break-even | the convolution dominates, not the upload; superseded by the device-only Burn pipeline (16) |
| Shared-point atoms on the GPU | 55.9 ms before and after | transfer-bound (see 1); kept for order parity |
| Raw Vulkan instead of wgpu | not implemented | wgpu already uses native Metal / Vulkan / DX12; transfers dominate |
| Burn IDW with `unfold4d` | 3.74 s end to end | `unfold4d` is a dense 121-channel convolution in Burn; replaced by shifted slices (15) |
| Compact layout alone for the CPU IDW | −9 % | memory was not the bottleneck; kept as part of (12) |
| Parallel decode of the GPU's 16-byte records | 12.2 → 12.6 ms | first-touch page faults on the 168 MB output dominate, not the arithmetic; superseded by planar output (22) |
| Workgroup tile of $e^{j\psi}$ for the GPU coarse step | 13.1 → 13.4 ms | the GPU caches already serve the shared reads; the cost was private-array indexing (23) |
| Named $W\_s$ sums in the GPU IDW | 9.4 → 9.9 ms | the compiler kept that 4-element array in registers |
| One flat `switch` over all adaptive strips in the GPU MMSE | 4.97 → 6.42 ms | neighbouring threads take different cases, which then run serially; replaced by the nested switch (24) |
| Band overlap for the GPU selection only | 27.3 → 29.5 ms | that path is short enough that the extra submissions cost more than they hide |
| `f16` upload of $z$ | upper bound 13.8 → 13.3 ms | measured by uploading half the bytes; not worth the conversion and the accuracy loss |
| 4 or more IDW lanes on the CPU | 76.9–77.7 ms vs 58.3 ms at 3 | not investigated |

## Open

- **$q^\* = q\_0$ in uniform regions (accuracy, both models):** eq. 9 averages the 4
  preprocessing angles, so a centre whose whole neighbourhood picked one sector keeps that
  sector's angle; plane fringes reach only 4 directions (median error 11.25°, see
  `model_comparison.md`). Candidate fix, a deviation from the paper: score only the
  $m/4 + 1$ strips of the winning sector (6 for $N = 11$) with $h\_q$, as Chao 2012 scored all
  windows. That adds about $6 \times 33$ reads per centre.
- **GPU selection output (`sar_filter_gpu`):** reads back the packed 16-byte record (24), decoded
  on the host into `Selected`; planes as in (22), or only the fields a caller needs, would cut
  that further.
- **CPU IDW, threshold shortcut:** where every neighbour's $h_k > 0.3\,\mathrm{Max}_c$ (common in
  coherent areas), $W_s$ is a convolution of $h [s = s]$ with the fixed $1/r$ kernel and could be
  computed for whole tiles at once; the threshold only matters where it excludes something.
- **CPU IDW, `f32` weights:** the weights do not need $f_{64}$ for a decision rounded to 20
  windows; `f32` would double the SIMD width. This changes results at rounding near-ties, so it
  is a trade-off against bit-identity with the current `f64` path.
- **df64 sums as 64-bit fixed point:** the phasor sums (coarse atoms, $\Omega$, strips) add
  numbers in $[-1, 1]$; scaled by $2^{40}$ and accumulated as pairs of `u32` with carry they
  would be exact and order-independent, and cheaper than TwoSum (3 integer operations instead
  of 6 floating ones with guards). Not tried.
- **df64 on WebGPU in Deno is ≈ 10× $f_{32}$, against 3.3× natively** on the same GPU, with
  the self-test passing with `fma`; the cause (bounds checks, naga's loop bounding, or other
  compile options in Deno's wgpu) is not yet known.
- **Revised centre, 3×3:** a network that only produces ranks 3 and 7 (and the middle sum) would
  need fewer than the 25 comparators now used (25).
- **CPU layout:** split real and imaginary parts into separate arrays for SIMD, still in
  $f_{64}$.
