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
on all cores.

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

---

## Tried, not kept

| Idea | Result | Why |
|---|---|---|
| $\Omega$ sum moved into `narrow_down` | no measurable change | the 25 reads cost the same wherever they happen; later absorbed into the atoms (1) |
| Separable 5×5 box sum (row sums $H$, then 5 additions) | −2 % single, CPU/GPU within noise | $\Omega$ was 25 of about 300 reads; superseded by the atoms (1), which make $\Omega$ free |
| Running-sum or integral-image $\Omega$ ($O(1)$ in the window width) | not implemented | rounding drifts along the row and breaks bit-identity between paths; no gain at width 5 |
| Fused Burn stages (one upload, one `conv2d`) | ≈ break-even | the convolution dominates, not the upload; kept as `narrow_select_burn` |
| Shared-point atoms on the GPU | 55.9 ms before and after | transfer-bound (see 1); kept for order parity |
| Raw Vulkan instead of wgpu | not implemented | wgpu already uses native Metal / Vulkan / DX12; transfers dominate |

## Open

- **GPU output record:** pack it from 24 to about 12 bytes per centre. Transfers dominate the
  GPU time.
- **GPU buffers:** keep them alive between calls, and overlap the upload / readback of
  consecutive bands.
- **CPU atom sums:** use unchecked reads; interior centres need no per-point check.
- **CPU layout:** split real and imaginary parts into separate arrays for SIMD, still in
  $f_{64}$.
