# `model::vieira` vs. `model::lee` (Lee et al., 2020 windows)

Comparison of the two window models through the window selection: the coarse step, the IDW
refinement and the directional vs. omnidirectional choice. Steps 3 (centre revision) and 4
(noise tables) do not depend on the windows, so they are not re-measured.

- **Figures and numbers:** `scripts/compare_models.py`, which writes `docs/model_comparison/`
  and `numbers.json`.
- **Windows:** `scripts/lee2020_masks.py` (`docs/lee2020/`).
- **Speed:** `cargo bench -p app --bench sar_filter`.

## Summary

1. **The pipeline works on both models.** Every stage and backend now runs any `WindowSet`:
   single, rayon, native GPU and Burn. vieira's results are **bit-identical** to the code before
   the refactor on all 4 backends (300×280 noisy image). The GPU and Burn backends match the f64
   CPU for the paper's windows, in both IDW modes, under the same near-tie rules as for vieira.
2. **The windows agree to a large extent.** The mean Jaccard overlap between the paper's window
   $q$ and vieira's window pointing the same way is 0.78; the lowest is 0.51 (Lee $q = 8$, a
   hand-drawn window that is off-centre).
3. **The literal eq. 9 fails at the $0/\pi$ wrap, as expected.** For fringes within about 15° of
   horizontal, the literal mean of $e^{j\gamma}$ points up to 64° away. That holds for both
   models. The doubled angle removes the failure (worst direction 16° instead of 64° at
   $\sigma = 0.8$).
4. **The best configuration is the paper's windows with the doubled angle.** It has the lowest
   mean error at every noise level (8.5° vs. vieira's 9.9° at $\sigma = 0.8$) and the most
   homogeneous selected windows.
5. **In uniform regions $q^\* = q\_0$.** This holds for both models and follows from eq. 9 itself:
   the IDW averages the 4 *preprocessing* angles, so where every neighbour picked the same
   sector it returns that sector's angle. Noise-free plane fringes therefore get only 4
   directions, with a median error of 11.25° = $\pi/16$. The 20 windows are only used where
   sectors mix (noise, curved fringes). This is a property of the paper's algorithm, not of
   either window set.
6. **Speed: the paper's windows are about 15 % faster on the CPU.** They read 81 points per
   centre in the coarse step instead of 121, because the preprocessing windows are 9×9. The two
   GPU backends take the same time for both models.

## 1. Windows

### Extraction

The extraction (`docs/lee2020/extracted_fig{1,2,3}.png` shows each figure next to what was read):

- **Source:** Figs. 1–3 of `LeePapers/Lee2020.pdf` are vector graphics, rendered at 600 dpi.
- **Reading:** every cell is pure black or white (margin 0.50 to the threshold), and every
  predicted grid line falls on a drawn line.
- **Output:** the generated point lists are in `lib/src/model/lee/masks.rs`.

| | paper (`lee`) | `vieira` ($11 \times 11$, $w = 3$) |
|---|---|---|
| preprocessing windows | Fig. 1, **9×9** grids: 41, 39, 41, 39 points; $\gamma\_s = \frac{3\pi}{32} + s\frac{\pi}{4}$ | bow-tie sectors, 61 points each; $\gamma\_s = \theta\_{q\_0(s)} = \frac{3\pi}{20} + s\frac{\pi}{4}$ |
| points read per centre (coarse step, atoms) | 81 | 121 |
| directional windows | Fig. 2, 20 hand-drawn windows, 29–37 points | 20 strips, 33–49 points |
| $\Omega$ | Fig. 3, 5×5 (drawn in a 9×9 grid) | 5×5 |
| initial window $q\_0(s)$ | closest to $\gamma\_s$: 2, 7, 12, 17 | sector centre: 3, 8, 13, 18 |
| IDW default | literal eq. 9 | doubled angle |

Things the figures show that the text does not:

- **Window sizes:** Fig. 1 and Fig. 3 are 9×9, while the text describes everything as 11×11.
- **Not point-symmetric:** 3 windows ($q = 7, 8, 18$).
- **Not mirror pairs:** the pairs $(q, 20 - q)$ differ by up to 20 cells ($q = 8$).

### Orientation

- **Paper:** angles are counter-clockwise on screen ($y$ up).
- **vieira:** $\theta$ is measured in $(x, \text{row})$ coordinates, i.e. clockwise on screen.
- **Mapping:** paper window $q$ points like vieira window $(20 - q) \bmod 20$. Matching the
  other way has a mean Jaccard of only 0.31. `screen_angle` puts both in one convention.
- **Storage:** the paper's windows are stored exactly as drawn. The literal IDW is not
  invariant under $\gamma \mapsto \pi - \gamma$, so mirroring them would change the result.

![Window overlap](docs/model_comparison/windows_overlap.png)

| Lee $q$ | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| points (Lee) | 33 | 33 | 31 | 31 | 33 | 31 | 37 | 30 | 29 | 31 | 33 | 33 | 31 | 31 | 33 | 31 | 37 | 31 | 30 | 31 |
| points (vieira) | 33 | 33 | 33 | 39 | 41 | 49 | 41 | 39 | 33 | 33 | 33 | 33 | 33 | 39 | 41 | 49 | 41 | 39 | 33 | 33 |
| Jaccard | 1.00 | 0.78 | 0.83 | 0.79 | 0.80 | 0.63 | 0.73 | 0.72 | 0.51 | 0.83 | 1.00 | 0.78 | 0.83 | 0.79 | 0.80 | 0.63 | 0.73 | 0.71 | 0.91 | 0.83 |

The paper's diagonal windows are thinner than vieira's: 31 points vs. 49 at $\pi/4$. vieira's
strip $\vert x\sin\theta - y\cos\theta\vert \le 1.5$ admits more lattice points on the diagonals.

### The R transcription (`magic_points_test.R`)

It is a cross-check only. Full list: `docs/lee2020/r_transcription_diff.md`. 3 of its 20
windows differ from Fig. 2:

| $q$ | difference |
|---|---|
| 7 | R has one extra cell, `[6,4]` (the R file already marks that row "This point") |
| 8 | R's window is a different shape: on 10 of 11 rows the band is shifted by 1–3 columns |
| 18 | R misses cell `[7,5]` |

## 2. Synthetic data with a known direction

The four configurations are each model with its default IDW and with the other mode. The runs
use `device="cpu"` (f64). The error is the angle between $q^\*$ (before the $\Omega$ choice) and
the true fringe direction, taken modulo $\pi$.

### Plane fringes

The setup:
- **Phase:** $\psi = k(x\sin\varphi + y\cos\varphi) + \sigma n$, with $k = 0.6$ rad/px and
  $n \sim \mathcal N(0, 1)$.
- **Images:** 64×64.
- **Directions:** 72 values of $\varphi$, offset so none coincides with a window.

![Plane fringes](docs/model_comparison/plane_error.png)

| $\sigma$ (rad) | vieira, doubled (default) | vieira, literal | lee, literal (default) | lee, doubled |
|---|---|---|---|---|
| 0 | 11.6° (39 %) | 11.6° (39 %) | 11.4° (39 %) | 11.4° (39 %) |
| 0.4 | 10.7° (44 %) | 11.4° (43 %) | 10.9° (45 %) | 10.0° (45 %) |
| 0.8 | 9.9° (49 %) | 11.6° (49 %) | 10.4° (53 %) | **8.5°** (54 %) |
| 1.2 | 9.7° (54 %) | 14.8° (48 %) | 10.5° (67 %) | **6.5°** (72 %) |

Each cell is the mean angular error, with the share of centres within one window step ($\pi/20$)
in brackets.

| $\sigma = 0.8$ | vieira, doubled | vieira, literal | lee, literal | lee, doubled |
|---|---|---|---|---|
| worst direction (mean error over its image) | 20.2° | 59.3° | 63.7° | 16.0° |
| $\Omega$ chosen | 19.6 % | 23.1 % | 20.2 % | 15.8 % |
| mean $h$ of the chosen window | 0.605 | 0.601 | 0.616 | 0.620 |

Notes:

- **$\sigma = 0$:** every image has a single coarse sector everywhere, so $q^\* = q\_0$ and the
  error is the distance from $\varphi$ to the 4 initial angles (see summary point 5). The
  sawtooth in the left panel is this quantisation.
- **Literal mode:** it breaks only near the horizontal (the peaks at 0° and 180°). Elsewhere it
  equals the doubled mode, which is why its mean error stays close.
- **The error falls as noise grows:** noise mixes the sectors on the coarse map, and only then
  can the IDW interpolate between them. This does not mean noise helps the filter: $h$ falls
  from 0.80 to 0.44.
- **Agreement:** the two default configurations give the same screen direction on 86 % of
  centres at $\sigma = 0$, 65 % at $\sigma = 0.8$ and 48 % at $\sigma = 1.2$.

### Circular fringes

The setup: $\psi = 0.0025\\, r^2$ on 256×256 (rate up to 0.9 rad/px at the corners), and the
true direction is the tangent.

![Circular fringes](docs/model_comparison/circular_error.png)

| | vieira, doubled | vieira, literal | lee, literal | lee, doubled |
|---|---|---|---|---|
| mean error, $\sigma = 0$ | 10.8° | 11.6° | 11.3° | 10.4° |
| mean error, $\sigma = 0.8$ | 9.5° | 11.7° | 11.5° | **8.1°** |
| $\sigma = 0.8$, rate < 0.3 rad/px | 9.3° | 14.9° | 18.7° | 8.4° |
| $\Omega$ chosen, $\sigma = 0.8$ | 25.6 % | 29.0 % | 25.8 % | 20.9 % |

The dark vertical band in the paper's map is the literal-IDW failure: it is where the true
direction is near horizontal ($0 \equiv \pi$). The 4-sector fan visible in both maps is
$q^\* = q\_0$ in uniform regions.

## 3. Real data

There is no ground truth here, only how the models behave and how far they agree.

| | vieira, doubled | vieira, literal | lee, literal | lee, doubled |
|---|---|---|---|---|
| `phi_raster_noisy` (128²): $\Omega$ chosen | 44.3 % | 54.2 % | 53.6 % | 41.0 % |
| mean $h$ of the chosen window | 0.880 | 0.874 | 0.876 | 0.883 |
| $q^\* \ne q\_0$ (the IDW changed the direction) | 80 % | 89 % | 91 % | 83 % |
| `swiss_alps` crop (rows 4000–5023, cols 5000–6023): $\Omega$ chosen | 38.2 % | 48.1 % | 47.4 % | 36.3 % |
| mean $h$ of the chosen window | 0.849 | 0.841 | 0.843 | 0.851 |
| $q^\* \ne q\_0$ | 85 % | 91 % | 92 % | 87 % |

The two default configurations agree badly on real data:

| | same direction | within one step | mean difference |
|---|---|---|---|
| `phi_raster_noisy` | 13 % | 37 % | 26° |
| `swiss_alps` crop | 8 % | 24 % | 33° |

Most of the disagreement is the literal mode: in the lee map, near-horizontal areas are turned
to about 90° (the dark purple regions).

![phi_raster directions](docs/model_comparison/phi_raster_directions.png)

The literal configurations choose $\Omega$ about 10 points more often, and their chosen windows
are slightly less homogeneous. A $q^\*$ pointing across the fringes is a poor strip, so $\Omega$
wins. With the doubled angle the paper's windows behave like vieira's or slightly better.

## 4. Speed

Criterion medians, 11×11, end to end (raw $z$ in, $e^{j\psi}$ and every transfer included),
Apple GPU via wgpu:

| backend | vieira 1024² | lee 1024² | vieira 2048² | lee 2048² |
|---|---|---|---|---|
| `single` | 434 ms | 361 ms | 1.79 s | 1.50 s |
| `cpu` (rayon) | 75.1 ms | 65.2 ms | 296 ms | 256 ms |
| `burn` | 203 ms | 203 ms | 904 ms | 892 ms |
| `gpu` (native WGSL) | 18.2 ms | 17.4 ms | 76.4 ms | 74.1 ms |

- **CPU:** the paper's windows save about 15 % because the coarse step reads 81 instead of 121
  points.
- **GPU:** the native kernel is limited by more than the reads (the same finding as for the
  shared-point atoms in `optimizations.md`).
- **Burn:** it uses dense 11×11 convolutions whatever the window shape, so the shape changes
  nothing.
- **vieira before vs. after the refactor:** 1.76 s → 1.79 s single, 301 → 296 ms rayon,
  75.4 → 76.4 ms gpu. This is within run-to-run noise; no regression is claimed or excluded
  below that level.

## Recommendation

1. **IDW: use the doubled angle for both models.** The literal eq. 9 is reproduced (it is
   `lee`'s default, as decided, and `idw="literal"` stays available), but it is wrong for
   near-horizontal fringes on every data set tested.
2. **The window shapes matter less than the IDW mode.** With the same IDW the two window sets
   end within about 1–3° of each other on synthetic data. The paper's windows are slightly
   better and 15 % faster on the CPU.
3. **The open problem is the $q^\* = q\_0$ quantisation, and it is common to both models.** A fix
   would deviate from the paper: for example, refine within the winning sector using the strips
   themselves, as Chao 2012 did with all 16 windows, but only on the 5 candidate strips of the
   sector. It is not implemented; it is listed in `optimizations.md` → Open.
