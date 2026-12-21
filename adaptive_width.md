# Adaptive MMSE strip width (vieira 9×9 / 11×11)

Since 2026-12-21 the filter picks the width of the strip it averages over **per pixel**. Before, the
width was fixed at $w = 3$. This report covers how the width is chosen, how the table was fitted,
how it was validated and what it costs. The code is in `lib/src/model/vieira/adaptive.rs` (rule),
`lib/src/model/fringe.rs` ($\hat k$) and `lib/src/model/vieira/strip_table.rs` (generated table).
The script is `scripts/adaptive_width.py`.

## 1. Why

Vieira's directional window $q$ is the strip

$$\vert x\sin\theta\_q - y\cos\theta\_q\vert \le \tfrac{w}{2}.$$

`scripts/strip_width_study.py` (`docs/strip_width/`) showed that no single $w$ is best everywhere:

- **Wide strips** are better on gentle fringes at low coherence. More pixels enter the mean, and
  the fringe barely changes across the strip.
- **Narrow strips** are better on steep fringes at high coherence. A wide strip mixes neighbouring
  fringe levels into the mean and biases it.

Picking the best fixed width separately for each simulated case lowered the error by 2.1 % on
average. The adaptive rule tries to get that gain without knowing the case.

## 2. The rule

For each centre $c$, the filter computes two quantities, both already available or cheap:

- the **noise limit** $\psi\_\xi(\vert\rho\vert, L)$ of the sigma range, from the noise table
  (coherence raster, or the local estimate $h\_{\hat q}$);
- the **local fringe rate** $\hat k$ in rad/px, the magnitude of the mean phase step over the
  $N \times N$ window:

$$S\_x = \sum u\_{x+1,y}\\,\bar u\_{x,y},\qquad S\_y = \sum u\_{x,y+1}\\,\bar u\_{x,y},\qquad
\hat k = \sqrt{(\arg S\_x)^2 + (\arg S\_y)^2},\qquad u = e^{j\psi}.$$

The width index is read from a table over 11 $\psi\_\xi$ bins × 10 $\hat k$ bins:

$$i = \mathrm{table}\big[b\_\psi\\,(n\_k + 1) + b\_k\big],\qquad
b\_\psi = \\#\\{\text{psi edges} \le \psi\_\xi\\},\quad b\_k = \\#\\{\text{k edges} \le \hat k\\},$$

and the MMSE (eqs. 3–7) averages strip $\hat q$ of width $w\_i$. Two things do **not** change:

- **The window selection.** The coarse step, IDW and strip-vs-$\Omega$ decision still run on the
  $w = 3$ strips. So $\hat q$ and $h\_{\hat q}$ are exactly those of the fixed default.
- **$\Omega$.** Where it is chosen, it is averaged as before. No width applies there.

Bin edges:

- $\psi\_\xi$ (rad): 0.08, 0.15, 0.25, 0.4, 0.6, 0.9, 1.3, 1.8, 2.3, 2.65
- $\hat k$ (rad/px): 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.3, 1.7

Candidate widths are $w \in \\{1, 1.5, 2, \dots, 5, 6, 7\\}$. The table uses 1.5 … 6.

![strip-width table](docs/adaptive_width/table.png)

## 3. Fitting the table

### Exact scoring from per-cell error sums

An adaptive pixel **is** the fixed-width result at the width its cell picks. The selection is the
same, and the MMSE of a centre depends only on its own strip. The Rust test
`adaptive_is_the_picked_fixed_width_per_pixel` checks this. So the error of *any* table can be
computed exactly without rerunning the filter.

`collect` runs the filter once per fixed width on every simulated case. For each case, width
$w$ and cell $c$, it stores the summed squared error $E\_{w,c}$ of the filtered phase, plus the
pixel counts and the $\Omega$ pixels. The error of a table $T$ on a case is then

$$E(T) = \sum\_c E\_{T(c),\\,c} + E\_\Omega.$$

### Simulations

The simulations use the surfaces and noise model of `lee2020_validate.py`, with known true phase
and 384² pixels per image. Each case is run twice: once with the true coherence raster ("raster")
and once with the local estimate ("local").

| | truth seeds | fringe scales | looks $L$ | $\vert\rho\vert$ |
|---|---|---|---|---|
| **training** | 0, 1 | 0.15, 0.3, 0.6, 1.0, 1.6 | 1, 4, 16, 30 | 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95, 0.98 |
| **held-out** | 5 | 0.2, 0.45, 0.8, 1.25, 2.0 | 1, 2, 4, 9, 30 | 0.3, 0.45, 0.6, 0.75, 0.85, 0.93 |

The held-out set shares no truth surface and no parameter value with the training set.

### Fit (`calibrate`)

1. **Normalise each case** by its own $w = 3$ error, $\tilde E\_{w,c} = E\_{w,c} / \sum\_{c^\prime} E\_{3,c^\prime}$.
   Without this, the noisiest cases would dominate the fit.
2. **Pool both coherence sources** into one table. Separate tables per source were mixed on
   held-out data: better for raster (9×9 0.9795, 11×11 0.9840 vs pooled 0.9797, 0.9850), worse
   for local (0.9762, 0.9791 vs 0.9753, 0.9777), and the 9×9 local fit alone left 1 % of cases
   more than 1 % worse. One table is simpler and works for either source.
3. **Pick per cell** the allowed width $b$ with the lowest pooled $\tilde E\_{b,c}$. The cell leaves
   $w = 3$ only if
   - this lowers its error by more than a **margin** of 1 %, and
   - the cell holds at least **5000** training pixels.

   Rare cells stay at the default instead of being fitted to noise.

**Choosing the regularisation** (held-out mean / worst, 9×9 raster, 9×9 local, 11×11 raster, 11×11 local):

| fit | 9 R | 9 L | 11 R | 11 L |
|---|---|---|---|---|
| widths 1–7, margin 0.002 | 0.9790 / 1.018 | 0.9739 / 1.018 | 0.9840 / 1.008 | 0.9766 / 1.007 |
| widths 1–7, margin 0.01 | 0.9791 / 1.018 | 0.9741 / 1.018 | 0.9842 / 1.008 | 0.9767 / 1.007 |
| widths 1–7, margin 0.03, rare cells kept | 0.9817 / 1.010 | 0.9761 / 1.013 | 0.9867 / 1.008 | 0.9776 / 1.007 |
| **widths 1.5–6, margin 0.01 (chosen)** | **0.9797 / 1.013** | **0.9753 / 1.010** | **0.9850 / 1.008** | **0.9777 / 1.005** |

The extreme widths 1 and 7 buy about 0.1 % of mean error but raise the worst case (9×9: 1.018,
and 3 % of the local cases more than 1 % worse). The chosen fit gives up that 0.1 % for a better
worst case. min_count values of 0, 2000 and 5000 gave identical held-out results; 20000 was worse
(9 raster 0.9824, 11 raster 0.9877).

## 4. Validation (held-out, `validate`)

Ratio of RMS phase errors, adaptive / fixed $w = 3$. Below 1 is better. 150 cases per row.
"Oracle" picks the best **fixed** width for each case after seeing the truth.

| window, coherence | mean | worst | best | better than $w=3$ | > 1 % worse | oracle mean |
|---|---|---|---|---|---|---|
| 9×9, raster | **0.9797** | 1.013 | 0.901 | 91 % | 0.7 % | 0.9814 |
| 9×9, local | **0.9753** | 1.010 | 0.799 | 88 % | 0 % | 0.9737 |
| 11×11, raster | **0.9850** | 1.008 | 0.932 | 91 % | 0 % | 0.9857 |
| 11×11, local | **0.9777** | 1.005 | 0.815 | 87 % | 0 % | 0.9807 |

- **Error reduction.** The mean RMS error falls by 1.5–2.5 %, and by up to 20 % on single cases.
  The largest gains are at $\vert\rho\vert = 0.93$ with the local estimate, fringe scale 1.25 and
  few looks, where the oracle width is 7. The worst case is 1.3 % worse: $\vert\rho\vert = 0.45$,
  $L = 1$, scale 0.8, 9×9 raster, where $w = 3$ is the oracle.
- **Against the oracle.** The rule matches the per-case oracle, and it beats the oracle in three
  of the four rows. A per-pixel choice can do better than any single width for a whole image.
- **Raster vs local.** The gain is larger with the local coherence estimate: 2.5 % vs 2.0 %
  (9×9) and 2.2 % vs 1.5 % (11×11). The cause was not investigated.
- **Module check.** The rebuilt module, run on the GPU, reproduces the offline score to
  $2.3 \times 10^{-10}$. Before the last GPU kernel changes it was $5.6 \times 10^{-16}$; the
  remaining difference is probably $f\_{32}$ rounding in the changed kernels.

![validation](docs/adaptive_width/validation.png)

### Real data (`swiss_alps`, 2048² crop)

| configuration | residues | pseudo-coherence (eq. 12) |
|---|---|---|
| 9×9, adaptive | **27 033** | **0.9604** |
| 9×9, $w = 3$ | 27 080 | 0.9600 |
| 11×11, adaptive | **27 009** | **0.9609** |
| 11×11, $w = 3$ | 27 260 | 0.9604 |

The adaptive width gives slightly fewer residues and a slightly higher pseudo-coherence. Widths
used (9×9, share of pixels):

| $w$ | 1.5 | 2 | 2.5 | 3 | 3.5 | 4 | 4.5 | 5 | 6 |
|---|---|---|---|---|---|---|---|---|---|
| share | 1.6 % | 3.4 % | 21.5 % | 21.1 % | 2.8 % | 1.7 % | 16.6 % | 13.0 % | 18.2 % |

GPU vs CPU agreement on this crop: median $\vert\Delta\hat\psi\vert = 5.4 \times 10^{-8}$ rad. On
0.0014 % of the pixels (9×9) the difference exceeds $10^{-3}$ rad. These pixels sit on selection or
sigma-range near-ties, at the same rate as with $w = 3$.

![swiss alps](docs/adaptive_width/swiss_alps.png)

## 5. Speed

The rule adds the fringe rate $\hat k$ (separable sums, one more pass on the GPU) and a table
lookup per centre. Criterion, Apple M3 Pro, idle machine, vieira 9×9, full output; medians:

| | CPU (rayon) 1024² | CPU 2048² | GPU 1024² | GPU 2048² |
|---|---|---|---|---|
| $w = 3$ (plain window set) | 92.5 ms | 360.8 ms | 7.71 ms | 31.1 ms |
| $w = 3$ through the rule (`FIXED9[DEFAULT_INDEX]`) | — | — | 7.95 ms | 32.3 ms |
| **adaptive** (`ADAPTIVE9`) | 104.3 ms | 401.4 ms | 9.88 ms | 33.6 ms |
| cost of adaptive | +13 % | +11 % | +28 % | +8 % |

On the GPU with phase-only output (`app/examples/gpu_profile.rs`, best of 6) the adaptive 2048²
filter takes 18.0 ms end to end. The `fringe_rows` pass adds 0.9 ms of 12.8 ms GPU time. The
Criterion numbers above include the conversion of the four result planes to records.

From Python (`validate`, 2048² Swiss Alps crop, median of 5 calls, float64 output arrays) the
GPU filter takes 53–64 ms and the CPU filter 447–588 ms. The GPU numbers include widening the
planes to NumPy float64, and their order between configurations is within run-to-run noise.

## 6. Using it

The adaptive width is the default for vieira 9×9 and 11×11. A fixed width can be chosen by hand:

| API | adaptive (default) | fixed |
|---|---|---|
| Rust | `vieira::ADAPTIVE9`, `ADAPTIVE11` | `vieira::FIXED9[i]`, `FIXED11[i]`, width `STRIP_WIDTHS[i]` (`FIXED9[DEFAULT_INDEX]` = $w = 3$) |
| Python | `lee2020_filter(..., width=None)` | `lee2020_filter(..., width=3.0)`, values from `MaskList.supported_widths(size)` |
| WASM | `FilterOptions.width = undefined` | `FilterOptions.width = 3`, values from `supportedWidths()` |

- `with_width=True` (Python) and `FilterResult.width` (Rust, WASM) return the width used per pixel.
  The value is $0$ where $\Omega$ was averaged.
- `filter.fringe_rate` exposes $\hat k$.
- `model="lee"` (the paper's fixed windows) has no width option.

## 7. Reproducing

```sh
source binds/python/.env/bin/activate
python scripts/adaptive_width.py collect      # ~10 min on the GPU, writes docs/adaptive_width/sums_*.npz
python scripts/adaptive_width.py calibrate    # writes strip_table.rs and calibration.json
(cd binds/python && maturin develop --release --features gpu)
python scripts/adaptive_width.py validate     # writes numbers.json and the figures
```
