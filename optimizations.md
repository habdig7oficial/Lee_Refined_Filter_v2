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
| 3 | $e^{j\psi} = z / \vert z \vert$ on the device | `gpu/select.wgsl`, `parallel::phasor_on_device` | removes a host pass and the $f_{64}$ upload | more accurate than `atan2`/`cos`/`sin` on GPU |
| 4 | Burn `conv2d` channel padding to a multiple of 4 | `parallel::kernels` | Burn fused 530 → ≈ 250 ms | identical (zero channels) |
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
| 15 | Burn IDW by shifted slices (not `unfold4d`) | `parallel::sar_filter_burn_core` | Burn 3.74 s → 0.885 s (−76 %) | same arithmetic |
| 16 | Coarse map kept on the device | `gpu/select.wgsl`, Burn pipeline | no readback between coarse step, IDW and selection | identical |
| 17 | Noise tables instead of per-pixel integration | `noise::NoiseTable` | $(\psi_\xi, \sigma_v^2)$ per pixel: 159 µs → 27 ns (≈ 5900×); one-off build 3–23 ms | $\le 10^{-6}$ rad / $10^{-5}$ rel. interpolation error |
| 18 | Lee pdf via the connection formula | `noise::lee` | $O(L)$ terms in every regime, no overflow for any $L$, no tail cancellation | more accurate than the direct formula |
| 19 | Revised centre: sorter chosen by measurement, $O(n)$ selection for large windows | `model::lee::revise` | 3×3: network 56 ms vs Rust `sort` 66 ms (1024², 1 thread); 11×11: select 541 ms vs `sort` 1111 ms | network bit-identical; select $\le 10^{-14}$ |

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

## 4. Burn `conv2d`: channel count multiple of 4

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

## 15. Burn IDW by shifted slices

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

Both GPU paths keep the coarse map ($\hat s$, $h$, $h_\Omega^2$) on the device between the coarse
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

Network up to 7×7, selection from 9×9 (Python `sorter="auto"`). With rayon the 3×3 revision
takes 8.6 ms. Measured per window in isolation, the ranking at $n = 9$ differs (insertion and
`sort` faster than the network), so the defaults follow the full-kernel numbers.

## Current timings

End to end at 2048² (Criterion), including the IDW refinement (Step 1):

| backend | Step 2 (no IDW) | Step 1, first version | Step 1, now |
|---|---|---|---|
| single | 0.971 s | 2.64 s | **1.76 s** |
| cpu (rayon) | 178 ms | 364 ms | **301 ms** |
| burn | 232 ms | 3.74 s | **885 ms** |
| gpu (native) | 56 ms | 75.5 ms | **75.4 ms** |

From Python (2048², best of 5): gpu 0.112 s, cpu 0.355 s, single 1.89 s, burn 1.0 s.

The IDW adds about 0.77 s single / 115 ms cpu / 19 ms native GPU.

---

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

## Open

- **$q^\* = q\_0$ in uniform regions (accuracy, both models):** eq. 9 averages the 4
  preprocessing angles, so a centre whose whole neighbourhood picked one sector keeps that
  sector's angle; plane fringes reach only 4 directions (median error 11.25°, see
  `model_comparison.md`). Candidate fix, a deviation from the paper: score only the
  $m/4 + 1$ strips of the winning sector (6 for $N = 11$) with $h\_q$, as Chao 2012 scored all
  windows. That adds about $6 \times 33$ reads per centre.
- **GPU output record:** pack it from 28 to about 12 bytes per centre (sector 2 bits, windows
  `u8`, magnitudes `f16` or `f32`). Transfers dominate the GPU time.
- **GPU buffers:** keep them alive between calls, and overlap the upload / readback of
  consecutive bands.
- **GPU IDW:** `refine_select` reads the 121 neighbours' 16-byte coarse records twice (once for
  $\mathrm{Max}_c$, once for the weights). A separate max-map pass and a 16×16 tile of the
  coarse map in workgroup memory would cut global reads.
- **CPU IDW, threshold shortcut:** where every neighbour's $h_k > 0.3\,\mathrm{Max}_c$ (common in
  coherent areas), $W_s$ is a convolution of $h [s = s]$ with the fixed $1/r$ kernel and could be
  computed for whole tiles at once; the threshold only matters where it excludes something.
- **CPU IDW, `f32` weights:** the weights do not need $f_{64}$ for a decision rounded to 20
  windows; `f32` would double the SIMD width. This changes results at rounding near-ties, so it
  is a trade-off against bit-identity with the current `f64` path.
- **CPU atom sums:** use unchecked reads; interior centres need no per-point check.
- **Revised centre, 3×3:** the best known 9-input sorting network has 25 comparators instead of
  Batcher's 28; a median-of-9-style network that only produces ranks 3 and 7 would need fewer.
- **CPU layout:** split real and imaginary parts into separate arrays for SIMD, still in
  $f_{64}$.
