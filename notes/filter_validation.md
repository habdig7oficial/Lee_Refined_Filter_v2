# Full filter (Step 5): sigma range + MMSE, validation

Validation of `lee2020_filter` (CPU) against a known true phase, and the choice of how the local
statistics are computed.

- **Figures and numbers:** `scripts/lee2020_validate.py`, which writes `docs/filter_validation/`
  and `numbers.json`.
- **Speed:** `cargo bench -p app --bench sar_filter -- lee2020_filter`.

## Summary

1. **How the window is unwrapped decides the result at low coherence.** The first
   implementation unwrapped around the (noisy) centre pixel. That drags the local mean towards
   the centre's own noise: at $L = 1$, $\vert\rho\vert = 0.3$ it left 44,626 of 72,747 residues.
   Lee 1998 (Sec. IV-A), whose eqs. 6–7 Lee 2020 reuses, unwraps around
   $\varphi\_0$, the phase of the complex average of the centre 3×3 pixels. Four variants are now
   implemented and switchable (`variant=`); see §1.
2. **Default: variant C (`"complex"`).** Range and unwrapping around $\varphi\_0$, local mean = phase
   of the phasor sum of the kept pixels. It is the best variant on every simulated case, and on
   the real image. The defaults decided from this report are listed in *Decisions*.
3. **The window set does not matter.** With variant C, vieira 11×11, vieira 9×9 and the paper's
   windows are within about 1–2° of each other everywhere. This closes the "is 11×11 worth it"
   question: not for this filter.
4. **On gentle fringes a 9×9 boxcar is better than every variant.** On steep fringes (up to
   1.7 rad/px) the boxcar blurs the fringes (46–48° error even at high coherence), and the Lee
   filter wins clearly from $\vert\rho\vert = 0.5$ ($L = 4$) or $0.7$ ($L = 1$).
5. **The paper's Table I is not reproduced.** Our simulation matches its unfiltered residue count
   (17,365 vs. 17,543 on 256²), but the paper reports 18 residues after filtering and we get
   about 1,400 on the same size. The paper's boxcar error is also half of ours, so its noise is
   probably not the Lee (1994) pdf it cites; the numbers cannot be compared directly (§5).

## Method

- **True phase:** a ramp plus Gaussian hills on 512×512, in two versions. "Gentle" has fringe
  rates up to 0.52 rad/px; at $L = 1$, $\vert\rho\vert = 0.3$ it has the paper's unfiltered residue
  density. "Steep" is the same surface ×3.3, up to 1.73 rad/px.
- **Noise:** $L$-look interferograms with coherence $\vert\rho\vert$:
  $z = \frac1L\sum s\_1 s\_2^\*$, $s\_1 = a$, $s\_2 = (\vert\rho\vert a + \sqrt{1 - \vert\rho\vert^2}\\, n) e^{-j\varphi}$,
  $a, n \sim \mathcal{CN}(0, 1)$. The phase then follows the Lee (1994) pdf the filter assumes.
  $\vert\rho\vert \in \{0.3, 0.5, 0.7, 0.9\}$, $L \in \{1, 4\}$.
- **Filter settings:** `NoiseStats(L)` (Lee pdf, table, $\xi = 0.9$), the true $\vert\rho\vert$ as the
  coherence raster unless stated, revision 3×3, eq. 6 on the observed centre.
- **Metrics (the paper's Table I):** residues (non-zero 2×2 loop sums), and the error
  $\operatorname{wrap}(\hat\psi - \varphi)$, reported as its standard deviation in degrees. The mean
  error is below 0.01 rad everywhere and is not shown. All on the same 502×502 pixels.
- **Baselines:** boxcar 5×5 and 9×9 (complex average of unit phasors).

## 1. The variants

| variant | unwrap anchor | sigma range centred on | local mean |
|---|---|---|---|
| `centre` (first implementation) | $\tilde\psi\_c$ | $\tilde\psi\_c$ | linear, $a + \bar d$ |
| A `literal` | $\varphi\_0$ (Lee 1998) | $\tilde\psi\_c$ (Lee 2020 as printed) | linear |
| B `anchor` | $\varphi\_0$ | $\varphi\_0$ | linear |
| C `complex` (default) | $\varphi\_0$ | $\varphi\_0$ | $\arg\sum e^{j\psi\_k}$ (Lee 1998's complex plane) |

$\varphi\_0 = \arg\sum\_{3 \times 3} e^{j\psi}$, $\tilde\psi\_c$ is the revised centre (Step 3). In all
variants $b = \max(0, (\mathrm{var} - \sigma\_v^2)/\mathrm{var})$ comes from the unwrapped phases
and eq. 6 filters the observed centre.

**Why the anchor matters.** Unwrapping $d\_k = \operatorname{wrap}(\psi\_k - a)$ around a point $a$
that is itself off by $\epsilon$ cuts every neighbour's distribution asymmetrically: the
linear mean $\bar d$ is pulled towards $\epsilon$. The centre pixel at $\vert\rho\vert = 0.3$ has a
noise std of about 88° ($L = 1$); $\varphi\_0$ averages 9 phasors and is much closer to the
truth. The sigma range has the same problem a second time: centred on a noisy value, it keeps
the neighbours that agree with that noise.

**Consequence for Step 3.** With B and C, the revised centre is not used (the range is centred
on $\varphi\_0$), so the pipeline skips the revision. It is used again if eq. 6 is given the revised
value (`centre="revised"`), which helps (§3).

## 2. Results: variants (vieira 11×11, gentle fringes)

![Variants](docs/filter_validation/variants.png)

Residues / error std:

| | $L = 1$, 0.3 | $L = 1$, 0.5 | $L = 1$, 0.7 | $L = 1$, 0.9 | $L = 4$, 0.3 | $L = 4$, 0.5 | $L = 4$, 0.7 | $L = 4$, 0.9 |
|---|---|---|---|---|---|---|---|---|
| unfiltered | 72,747 / 88° | 54,805 / 77° | 31,110 / 62° | 6,975 / 40° | 43,018 / 70° | 11,931 / 48° | 1,146 / 28° | 4 / 11.8° |
| boxcar 5×5 | 3,412 / 42° | 226 / 21° | 2 / 12° | 0 / 6.4° | 10 / 16° | 0 / 8.5° | 0 / 5.0° | 0 / 2.3° |
| boxcar 9×9 | **188 / 22°** | **8 / 12°** | **0 / 7.0°** | **0 / 3.7°** | **0 / 9.2°** | **0 / 4.9°** | **0 / 3.0°** | **0 / 1.6°** |
| `centre` | 44,626 / 72° | 24,166 / 55° | 8,404 / 38° | 1,929 / 20° | 14,149 / 45° | 2,391 / 24° | 314 / 10.4° | 4 / 4.9° |
| A `literal` | 15,721 / 63° | 6,559 / 44° | 2,735 / 33° | 1,811 / 20° | 3,743 / 37° | 2,138 / 23° | 316 / 10.4° | 4 / 4.9° |
| B `anchor` | 9,801 / 53° | 2,483 / 30° | 182 / 17° | 0 / 10.7° | 793 / 22° | 4 / 12.0° | 0 / 7.6° | 0 / 4.1° |
| C `complex` | 5,481 / 44° | 1,713 / 27° | 164 / 17° | 0 / 10.7° | 616 / 21° | 4 / 11.8° | 0 / 7.6° | 0 / 4.1° |

- **Ranking:** C ≤ B ≪ A < `centre` in every case. C and B differ only at low coherence, where
  the phasor mean is more robust than the linear mean.
- **A (the paper as printed) gains little at high coherence:** a range centred on the revised
  centre keeps rejecting good pixels (at $L = 4$, 0.7 it equals `centre`).
- **The paper's windows behave the same:** `lee, complex` is within 0.5–2° of
  `vieira 11x11, complex` (numbers in `numbers.json`).

![Maps](docs/filter_validation/simulation_maps.png)

## 3. Window sets and ablations (variant C unless stated)

![Window sets](docs/filter_validation/window_sets.png)

| gentle fringes | $L = 1$, 0.3 | $L = 1$, 0.7 | $L = 4$, 0.3 | $L = 4$, 0.7 |
|---|---|---|---|---|
| vieira 11×11 | 5,481 / 44° | 164 / 16.6° | 616 / 20.7° | 0 / 7.6° |
| vieira 9×9 | 5,629 / 46° | 182 / 17.1° | 633 / 21.4° | 0 / 7.7° |
| lee (literal IDW) | 5,955 / 46° | 156 / 17.4° | 620 / 21.7° | 0 / 7.9° |
| lee (doubled IDW) | 5,676 / 45° | 158 / 16.8° | 625 / 21.1° | 0 / 7.6° |
| vieira 11×11, `centre="revised"` | 5,503 / 44° | 164 / **15.3°** | 616 / **20.1°** | 0 / **6.0°** |
| vieira 11×11, local coherence | **4,628 / 43°** | **54 / 12.3°** | 956 / 32.8° | 0 / 11.9° |
| A `literal`, no revision | 15,847 / 64° | 3,184 / 37° | 3,925 / 39° | 573 / 19.6° |
| A `literal`, revision 3×3 | 15,721 / 63° | 2,735 / 33° | 3,743 / 37° | 316 / 10.4° |

- **Window sets:** equal within about 1–2°.
- **The revised centre in eq. 6** lowers the error at every coherence (most at high coherence:
  7.6° → 6.0° at $L = 4$, 0.7) and leaves the residues unchanged. It is a cheap improvement to
  consider for the default.
- **Local coherence instead of the true raster:** better at $L = 1$, worse at $L = 4$. The local
  $\vert\langle e^{j\psi}\rangle\vert$ is not the coherence (it is biased by the window size and by
  any fringe left in the window). A likely explanation, not measured here: at $L = 1$ it falls
  below the true $\vert\rho\vert$, which raises $\sigma\_v^2$ and smooths more. With a real
  coherence raster available, use it.
- **The revision matters for A** (it sets the range centre): at $L = 4$, 0.7 it halves the
  error. For C it only matters through `centre="revised"`.

## 4. Steep fringes (up to 1.73 rad/px)

| | $L = 1$, 0.3 | $L = 1$, 0.7 | $L = 1$, 0.9 | $L = 4$, 0.5 | $L = 4$, 0.7 | $L = 4$, 0.9 |
|---|---|---|---|---|---|---|
| boxcar 5×5 | 6,464 / 52° | 1,010 / 22° | 512 / 15.7° | 682 / 18.0° | 283 / 14.1° | 90 / 12.6° |
| boxcar 9×9 | **3,038** / 53° | 1,182 / 46° | 644 / 47° | 840 / 46° | 472 / 47° | 216 / 48° |
| vieira 11×11, C | 8,215 / 53° | 1,497 / 24° | 396 / 17.5° | 525 / 17.7° | **42 / 11.6°** | **0 / 5.9°** |
| lee doubled, C | 8,226 / 53° | **1,329 / 23°** | **360 / 17.0°** | **454 / 17.3°** | 40 / 11.3° | 0 / 5.8° |
| vieira 11×11, `centre` | 48,033 / 75° | 12,995 / 42° | 4,132 / 25° | 4,645 / 28° | 832 / 15.6° | 14 / 8.5° |

This is what the directional windows are for: the 9×9 boxcar averages across fringes and its
error stays at 46–48° even without noise. The Lee filter follows the fringes; from moderate
coherence it beats both boxcars on residues and error.

## 5. Real data and the paper

**`swiss_alps`** (NISAR L-band, rows 4000–5023, cols 5000–6023, 6×5 looks, so $L = 30$; mean
coherence 0.52), with its coherence raster. Pseudo-coherence is eq. 12 over 3×3 windows.

| | residues | pseudo-coherence |
|---|---|---|
| unfiltered | 50,286 | 0.834 |
| boxcar 5×5 | 2,136 | 0.985 |
| boxcar 9×9 | 448 | 0.995 |
| vieira 11×11, `centre` | 27,867 | 0.918 |
| vieira 11×11, A `literal` | 20,225 | 0.925 |
| vieira 11×11, B `anchor` | 5,925 | 0.961 |
| vieira 11×11, C `complex` | 5,793 | 0.962 |
| lee, C | 5,855 | 0.961 |
| vieira 9×9, C | 5,783 | 0.961 |
| vieira 11×11, C, local coherence | 7,011 | 0.946 |

In the zoom, what C leaves noisy are the low-coherence patches. The boxcars give
higher pseudo-coherence, which partly measures smoothness and rewards blurring; there is no
truth here.

![swiss_alps](docs/filter_validation/swiss_alps.png)

**Lee 2020, Table I** (256², $\vert\rho\vert = 0.3$, residues / variance of the difference):
unfiltered 17,543; boxcar 243 / 0.039 rad²; Lee 1998 47 / 0.023; refined 14 / 0.017; proposed
18 / 0.023. Ours, gentle truth at $L = 1$ (same unfiltered density), scaled to 256²: boxcar 9×9
about 48 / 0.15 rad²; variant C about 1,400 / 0.60 rad².

- Our boxcar leaves fewer residues than the paper's but has 4× its error variance. No single
  noise level of the Lee pdf matches both of the paper's boxcar numbers, so the paper's noise is
  probably generated differently (its procedure is only cited, refs. [6], [16], [17]).
- Even so, the paper's ordering (Lee filters ≪ boxcar in residues) does not appear on our
  gentle simulation. It does on steep fringes (§4). Whether the remaining gap is the noise model
  or something else in the method is open; the anchor was the one large difference we found
  between the implementation and the papers' text.

## 6. Speed

Criterion medians, end to end (raw $z$ in), Apple silicon; CPU table first, GPU below.
The `sar_filter` column (window selection only) is from an earlier run of the same benchmark.

| | `sar_filter` 1024² | full filter 1024² | `sar_filter` 2048² | full filter 2048² |
|---|---|---|---|---|
| vieira 11×11, C, single thread | 434 ms | 574 ms | 1.79 s | 2.47 s |
| vieira 11×11, C, rayon | 75.1 ms | 102 ms | 296 ms | 406 ms |
| vieira 11×11, A (with revision), single thread | | 633 ms | | 2.76 s |
| vieira 11×11, A, rayon | | 110 ms | | 469 ms |
| vieira 9×9, C, rayon | 58.8 ms | 85.3 ms | 230 ms | 332 ms |
| lee, C, rayon | 65.2 ms | 90.3 ms | 256 ms | 356 ms |

- **The MMSE stage costs about a third of the window selection** (+140 ms single, +27 ms rayon at
  1024² for vieira 11×11): one pass over the window, 9 phasor reads for $\varphi\_0$, one table
  lookup.
- **The revision** (variants A and `centre`, or `centre="revised"`) adds about 60 ms single /
  8 ms rayon at 1024², the 3×3 network-sort figure of Step 3. C skips it.

**GPU (native WGSL, `device="gpu"`, added 2026-12-21).** The whole filter runs on the device in
$f\_{32}$ (`gpu::lee2020_filter_gpu`, details in `optimizations.md` §21):

| | 1024² | 2048² |
|---|---|---|
| vieira 9×9, C, revised centre (default), rayon CPU, same session | 93.1 ms | 373 ms |
| vieira 9×9, C, revised centre (default), **gpu** | **16.8 ms** | **67.3 ms** |
| vieira 11×11, C, gpu | 18.4 ms | 73.6 ms |
| vieira 11×11, A, gpu | 18.3 ms | 74.1 ms |

After the GPU host and kernel work (`optimizations.md` §22–23), idle Criterion run, same benchmark:

| | 1024² | 2048² |
|---|---|---|
| vieira 9×9, C, rayon CPU | 92.5 ms | 361 ms |
| vieira 9×9, C, **gpu** | **7.7 ms** | **31.1 ms** |
| vieira 9×9, adaptive width (now the default), rayon CPU | 104 ms | 401 ms |
| vieira 9×9, adaptive width, **gpu** | **9.9 ms** | **33.6 ms** |
| vieira 11×11, C, gpu | 8.2 ms | 34.0 ms |
| vieira 11×11, A, gpu | 8.3 ms | 33.7 ms |

- About 5.5× the rayon CPU before that work, 11–13× after. From Python at 2048² (before): 95 ms
  gpu vs 401 ms cpu.
- **Same results to $f\_{32}$ rounding:** median $\vert\Delta\hat\psi\vert \approx 6 \times 10^{-8}$ rad.
  No centre of the Rust test images (every variant, centre value, window set and revision side)
  differs by more than $10^{-3}$ rad; on a 2048² image 16 of 4.2 M centres do (selection or
  sigma-range near-ties). The accuracy numbers of this report therefore hold for the GPU too.
- The MMSE pass is free in practice: the GPU full filter is as fast as the GPU window selection
  alone (71 ms), because it reads back a 16-byte result instead of the 28-byte selection record.

## Decisions (2026-12-21)

| setting | default | why |
|---|---|---|
| MMSE variant | C `"complex"` | best variant in every case (§2); **final** (user, 2026-12-21); the others stay selectable with `variant=` for comparison |
| centre in eq. 6 | `"revised"` | lower error in every case at equal residues (§3), for one 3×3 revision pass (about 8 ms rayon at 1024²) |
| window set | vieira 9×9 | as accurate as 11×11 and the paper's windows, here and in `model_comparison.md`; the fastest |
| MMSE strip width | adaptive (vieira 9×9 / 11×11) | per centre from $(\psi\_\xi, \hat k)$, held-out RMS error 1.5–2.5 % below fixed $w = 3$ on average, as good as the best fixed width per case, worst case +1.3 %; about +10 % run time; `width=` fixes it (`adaptive_width.md`) |
| device (Python) | `"gpu"` | native WGSL kernels, falling back to `"cpu"` with a `RuntimeWarning` |

The tables below predate the adaptive strip width (they use $w = 3$); its effect is measured in
`adaptive_width.md`. The new default configuration, measured with the same script (row
`default: vieira 9x9, complex, revised centre` in `numbers.json`), residues / error std:

| gentle fringes | $L = 1$, 0.3 | $L = 1$, 0.7 | $L = 1$, 0.9 | $L = 4$, 0.3 | $L = 4$, 0.7 | $L = 4$, 0.9 |
|---|---|---|---|---|---|---|
| vieira 11×11, C, observed centre (before) | 5,481 / 44.2° | 164 / 16.6° | 0 / 10.7° | 616 / 20.7° | 0 / 7.6° | 0 / 4.1° |
| **vieira 9×9, C, revised centre (default)** | 5,637 / 45.5° | 182 / 15.9° | 0 / 7.9° | 635 / 20.9° | 0 / 6.1° | 0 / 3.3° |

| steep fringes | $L = 1$, 0.7 | $L = 1$, 0.9 | $L = 4$, 0.5 | $L = 4$, 0.7 |
|---|---|---|---|---|
| vieira 11×11, C, observed centre (before) | 1,497 / 23.7° | 396 / 17.5° | 525 / 17.7° | 42 / 11.6° |
| **vieira 9×9, C, revised centre (default)** | 1,431 / 22.1° | 355 / 13.1° | 482 / 15.2° | 48 / 9.2° |

On `swiss_alps` the default leaves 5,769 residues (pseudo-coherence 0.964), against 5,793 /
0.962 before. Python: `filter.lee2020_filter(z, filter.NoiseStats(L))` and `filter.sar_filter(z)`
now use vieira 9×9 (`size=None`; `model="lee"` stays 11×11); Rust:
`lib::model::vieira::DEFAULT_WINDOW`, `FilterOptions::default()`.

## The options compared

| option | for | against |
|---|---|---|
| **C `complex`** (default now) | best everywhere measured; fastest (no revision pass) | deviates from Lee 2020's "range around $\psi\_c$"; Step 3 unused unless `centre="revised"` |
| B `anchor` | real-plane mean as Lee 1998 IV-A; ties C from moderate coherence | worse than C at low coherence |
| A `literal` | the papers as printed (anchor from Lee 1998, range from Lee 2020) | 3–6× more residues than C |
| `centre` | none | the first implementation; kept for comparison |

Independently: `centre="revised"` (revised centre in eq. 6) improved the error in every case
tested and costs one 3×3 revision pass; it is now the default.

All the comparison tables above (§1–§5) were run with eq. 6 on the observed centre
(`centre="observed"`, pinned in the script) unless a row says otherwise.
