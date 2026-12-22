# `model::vieira` (11×11 and 9×9) vs. `model::lee` (Lee et al., 2020 windows)

Comparison of the window models through the window selection: the coarse step, the IDW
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
4. **The best configurations are the 9×9-coarse ones with the doubled angle:** the paper's
   windows and vieira 9×9 tie (8.5° and 8.4° mean error at $\sigma = 0.8$, against 9.9° for
   vieira 11×11). The gain over vieira 11×11 comes from the coarse-step size, not from the
   paper's hand-drawn shapes.
5. **In uniform regions $q^\* = q\_0$.** This holds for both models and follows from eq. 9 itself:
   the IDW averages the 4 *preprocessing* angles, so where every neighbour picked the same
   sector it returns that sector's angle. Noise-free plane fringes therefore get only 4
   directions, with a median error of 11.25° = $\pi/16$. The 20 windows are only used where
   sectors mix (noise, curved fringes). This is a property of the paper's algorithm, not of
   either window set.
6. **Speed: the paper's windows are about 15 % faster on the CPU than vieira 11×11.** They read
   81 points per centre in the coarse step instead of 121, because the preprocessing windows are
   9×9. The two GPU backends take the same time for both models.
7. **vieira 9×9 is the like-for-like comparison, and it is as accurate as the paper's windows.**
   Its premask sectors are 9×9, like the paper's Fig. 1, and match them closely (Jaccard 0.87–0.91,
   against 0.64–0.67 for the 11×11 sectors). With the doubled IDW it has the lowest worst-direction
   error of all configurations (14.6° vs. 16.0° for lee, 20.2° for vieira 11×11 at
   $\sigma = 0.8$), and the same mean error as lee (8.4° vs. 8.5°), although it has only
   $m = 16$ windows. It is also the fastest on the CPU (12 % faster than lee) and in Burn (26 %).

## Window sets compared

| key | windows | $m$ | coarse step | IDW neighbourhood | margin $e$ |
|---|---|---|---|---|---|
| `vieira11` | `MaskList(11)` | 20 | 11×11 bow-tie sectors | 11×11 | 5 |
| `vieira9` | `MaskList(9)` | 16 | 9×9 bow-tie sectors | 9×9 | 4 |
| `lee` | the paper's Figs. 1–3 | 20 | 9×9 (Fig. 1) | 11×11 | 5 |

- **Shapes:** `vieira9` returns maps 2 pixels larger in each dimension, so every output is cropped
  to the common interior (margin 5). All the numbers below are on the same pixels.
- **Direction step:** `vieira9`'s windows are $\pi/16 = 11.25°$ apart (half step 5.6°), the
  others $\pi/20 = 9°$ (half step 4.5°). The "within one step" shares use $\pi/20$ for all three,
  which slightly disadvantages `vieira9`.
- **Homogeneity:** $h$ is not directly comparable between window sets of different sizes: a
  smaller window has a higher $|\langle e^{j\psi}\rangle|$ on noise alone. Compare $h$ within a set.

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
vieira 9×9's 16 directional windows have 27–39 points (mean 30.5), close to the paper's 29–37
(mean 32.0); vieira 11×11 has 33–49 (mean 37.4). All three use a 5×5 $\Omega$.

### Preprocessing windows

The paper's preprocessing window $s$ points like vieira's premask sector $3 - s$ (the same
mirror as the directional windows).

![Preprocessing windows](docs/model_comparison/pre_windows_overlap.png)

| Lee $s$ | points (Lee) | vieira 9×9 sector $3 - s$ | Jaccard | vieira 11×11 sector $3 - s$ | Jaccard |
|---|---|---|---|---|---|
| 0 | 41 | 45 | 0.91 | 61 | 0.67 |
| 1 | 39 | 45 | 0.87 | 61 | 0.64 |
| 2 | 41 | 45 | 0.91 | 61 | 0.67 |
| 3 | 39 | 45 | 0.87 | 61 | 0.64 |

Every point of the paper's windows lies inside vieira's 9×9 sector: the 4–6 extra points of
vieira 9×9 are cells along the bow-tie edges. So the paper's coarse step is essentially vieira's
9×9 premask, slightly thinned.

### The R transcription (`magic_points_test.R`)

It is a cross-check only. Full list: `docs/lee2020/r_transcription_diff.md`. 3 of its 20
windows differ from Fig. 2:

| $q$ | difference |
|---|---|
| 7 | R has one extra cell, `[6,4]` (the R file already marks that row "This point") |
| 8 | R's window is a different shape: on 10 of 11 rows the band is shifted by 1–3 columns |
| 18 | R misses cell `[7,5]` |

## 2. Synthetic data with a known direction

The six configurations are each window set with its default IDW and with the other mode. The runs
use `device="cpu"` (f64). The error is the angle between $q^\*$ (before the $\Omega$ choice) and
the true fringe direction, taken modulo $\pi$.

### Plane fringes

The setup:
- **Phase:** $\psi = k(x\sin\varphi + y\cos\varphi) + \sigma n$, with $k = 0.6$ rad/px and
  $n \sim \mathcal N(0, 1)$.
- **Images:** 64×64.
- **Directions:** 72 values of $\varphi$, offset so none coincides with a window.

![Plane fringes](docs/model_comparison/plane_error.png)

| $\sigma$ (rad) | vieira 11×11, doubled (default) | vieira 11×11, literal | vieira 9×9, doubled (default) | vieira 9×9, literal | lee, literal (default) | lee, doubled |
|---|---|---|---|---|---|---|
| 0 | 11.6° (39 %) | 11.6° (39 %) | 11.3° (39 %) | 11.3° (39 %) | 11.4° (39 %) | 11.4° (39 %) |
| 0.4 | 10.7° (44 %) | 11.4° (43 %) | **9.8°** (43 %) | 10.7° (43 %) | 10.9° (45 %) | 10.0° (45 %) |
| 0.8 | 9.9° (49 %) | 11.6° (49 %) | **8.4°** (55 %) | 10.3° (54 %) | 10.4° (53 %) | **8.5°** (54 %) |
| 1.2 | 9.7° (54 %) | 14.8° (48 %) | 6.6° (70 %) | 10.8° (65 %) | 10.5° (67 %) | **6.5°** (72 %) |

Each cell is the mean angular error, with the share of centres within $\pi/20$ in brackets.

| $\sigma = 0.8$ | vieira 11×11, doubled | vieira 11×11, literal | vieira 9×9, doubled | vieira 9×9, literal | lee, literal | lee, doubled |
|---|---|---|---|---|---|---|
| worst direction (mean error over its image) | 20.2° | 59.3° | **14.6°** | 59.5° | 63.7° | 16.0° |
| $\Omega$ chosen | 19.6 % | 23.1 % | 9.4 % | 14.0 % | 20.2 % | 15.8 % |
| mean $h$ of the chosen window | 0.605 | 0.601 | 0.624 | 0.618 | 0.616 | 0.620 |

Notes:

- **$\sigma = 0$:** every image has a single coarse sector everywhere, so $q^\* = q\_0$ and the
  error is the distance from $\varphi$ to the 4 initial angles (see summary point 5). The
  sawtooth in the left panel is this quantisation.
- **Literal mode:** it breaks only near the horizontal (the peaks at 0° and 180°). Elsewhere it
  equals the doubled mode, which is why its mean error stays close.
- **The error falls as noise grows:** noise mixes the sectors on the coarse map, and only then
  can the IDW interpolate between them. This does not mean noise helps the filter: $h$ falls
  from 0.80 to 0.44.
- **vieira 9×9 vs. lee, doubled:** the same mean error at every $\sigma$ (within 0.2°). Fewer
  directions ($m = 16$) cost nothing here, because the error is dominated by the coarse
  quantisation and the noise, not by the window step. vieira 9×9 picks $\Omega$ about half as
  often on plane fringes (0 % at $\sigma = 0$, against 17–21 % for the others).
- **Agreement:** vieira 11×11 and lee (defaults) give the same screen direction on 86 % of
  centres at $\sigma = 0$, 65 % at $\sigma = 0.8$ and 48 % at $\sigma = 1.2$.

### Circular fringes

The setup: $\psi = 0.0025\\, r^2$ on 256×256 (rate up to 0.9 rad/px at the corners), and the
true direction is the tangent.

![Circular fringes](docs/model_comparison/circular_error.png)

| | vieira 11×11, doubled | vieira 11×11, literal | vieira 9×9, doubled | vieira 9×9, literal | lee, literal | lee, doubled |
|---|---|---|---|---|---|---|
| mean error, $\sigma = 0$ | 10.8° | 11.6° | 10.5° | 11.2° | 11.3° | 10.4° |
| mean error, $\sigma = 0.8$ | 9.5° | 11.7° | 8.2° | 11.3° | 11.5° | **8.1°** |
| $\sigma = 0.8$, rate < 0.3 rad/px | 9.3° | 14.9° | 9.7° | 18.6° | 18.7° | 8.4° |
| $\sigma = 0.8$, rate 0.3–0.6 rad/px | 9.1° | 10.9° | 7.3° | 10.0° | 9.9° | **7.2°** |
| $\Omega$ chosen, $\sigma = 0.8$ | 25.6 % | 29.0 % | 17.9 % | 22.1 % | 25.8 % | 20.9 % |

The dark vertical band in the paper's map is the literal-IDW failure: it is where the true
direction is near horizontal ($0 \equiv \pi$). The 4-sector fan visible in every map is
$q^\* = q\_0$ in uniform regions. vieira 9×9 and lee (doubled) are again within 0.1–1.3° of each
other; vieira 9×9 is slightly worse only at low fringe rates (9.7° vs. 8.4°), where its smaller
IDW neighbourhood (9×9 instead of 11×11) averages fewer coarse sectors.

## 3. Real data

There is no ground truth here, only how the models behave and how far they agree.

| | vieira 11×11, doubled | vieira 11×11, literal | vieira 9×9, doubled | vieira 9×9, literal | lee, literal | lee, doubled |
|---|---|---|---|---|---|---|
| `phi_raster_noisy` (128²): $\Omega$ chosen | 44.3 % | 54.2 % | 36.1 % | 48.0 % | 53.6 % | 41.0 % |
| mean $h$ of the chosen window | 0.880 | 0.874 | 0.883 | 0.877 | 0.876 | 0.883 |
| $q^\* \ne q\_0$ (the IDW changed the direction) | 80 % | 89 % | 79 % | 87 % | 91 % | 83 % |
| `swiss_alps` crop (rows 4000–5023, cols 5000–6023): $\Omega$ chosen | 38.2 % | 48.1 % | 33.5 % | 43.7 % | 47.4 % | 36.3 % |
| mean $h$ of the chosen window | 0.849 | 0.841 | 0.847 | 0.840 | 0.843 | 0.851 |
| $q^\* \ne q\_0$ | 85 % | 91 % | 83 % | 89 % | 92 % | 87 % |

The default configurations agree badly with lee on real data, and well with each other:

| defaults compared | image | same direction | within $\pi/20$ | within $\pi/16$ | mean difference |
|---|---|---|---|---|---|
| vieira 11×11 – lee | `phi_raster_noisy` | 13 % | 37 % | 37 % | 26° |
| vieira 11×11 – lee | `swiss_alps` crop | 8 % | 24 % | 24 % | 33° |
| vieira 9×9 – lee | `phi_raster_noisy` | 3 % | 27 % | 33 % | 27° |
| vieira 9×9 – lee | `swiss_alps` crop | 2 % | 19 % | 24 % | 32° |
| vieira 11×11 – vieira 9×9 | `phi_raster_noisy` | 8 % | 65 % | 73 % | 10° |
| vieira 11×11 – vieira 9×9 | `swiss_alps` crop | 7 % | 59 % | 67 % | 12° |

- **"Same direction" is low between vieira 9×9 and the others** by construction: its 16 window
  directions are mostly not among the 20 of the others, so only the within-a-step columns are
  meaningful there.
- **Most of the disagreement with lee is the literal mode:** in the lee map, near-horizontal
  areas are turned to about 90° (the dark purple regions). The two vieira sizes, both doubled,
  differ by only 10–12° on average.

![phi_raster directions](docs/model_comparison/phi_raster_directions.png)

The literal configurations choose $\Omega$ about 10 points more often, and their chosen windows
are slightly less homogeneous. A $q^\*$ pointing across the fringes is a poor strip, so $\Omega$
wins. With the doubled angle the paper's windows behave like vieira's or slightly better. vieira 9×9
picks $\Omega$ least often of all (36 % / 34 %).

## 4. Speed

Criterion medians, end to end (raw $z$ in, $e^{j\psi}$ and every transfer included), Apple GPU
via wgpu. Each set has its own interior size, which differs by under 1 % at these sizes:

| backend | vieira 11×11, 1024² | vieira 9×9, 1024² | lee, 1024² | vieira 11×11, 2048² | vieira 9×9, 2048² | lee, 2048² |
|---|---|---|---|---|---|---|
| `single` | 434 ms | **318 ms** | 361 ms | 1.79 s | **1.33 s** | 1.50 s |
| `cpu` (rayon) | 75.1 ms | **58.8 ms** | 65.2 ms | 296 ms | **230 ms** | 256 ms |
| `burn` | 203 ms | **149 ms** | 203 ms | 904 ms | **606 ms** | 892 ms |
| `gpu` (native WGSL) | 18.2 ms | **16.2 ms** | 17.4 ms | 76.4 ms | 73.7 ms | 74.1 ms |

The vieira 9×9 row was measured in a separate run (2026-12-21) from the other two.

- **CPU:** the paper's windows save about 15 % against vieira 11×11 because the coarse step reads
  81 instead of 121 points. vieira 9×9 reads the same 81 points and saves another 12 %: its IDW
  neighbourhood is 9×9 (81 offsets instead of 121) and its windows are smaller.
- **GPU:** the native kernel is limited by more than the reads (the same finding as for the
  shared-point atoms in `optimizations.md`).
- **Burn:** it uses dense $N \times N$ convolutions whatever the window shape, so the paper's
  shapes change nothing against vieira 11×11; only the side $N$ matters (9×9 is 33 % faster).
- **vieira before vs. after the refactor:** 1.76 s → 1.79 s single, 301 → 296 ms rayon,
  75.4 → 76.4 ms gpu. This is within run-to-run noise; no regression is claimed or excluded
  below that level.

## Recommendation

1. **IDW: use the doubled angle for both models.** The literal eq. 9 is reproduced (it is
   `lee`'s default, as decided, and `idw="literal"` stays available), but it is wrong for
   near-horizontal fringes on every data set tested.
2. **The window shapes matter less than the IDW mode.** With the same (doubled) IDW the three
   window sets end within about 1–3° of each other on synthetic data. At equal size, vieira 9×9
   and the paper's windows are equally accurate (8.4° vs. 8.5° at $\sigma = 0.8$), and both
   beat vieira 11×11 (9.9°). vieira 9×9 has the lowest worst-direction error and is the fastest
   on the CPU and in Burn.
3. **Which to use:** for following the paper, `lee` with `idw="doubled"`. For speed at the same
   accuracy, vieira 9×9. vieira 11×11 has no advantage in these tests.
   **Decided 2026-12-21: vieira 9×9 is the default window set** (Python `size=None`, Rust
   `vieira::DEFAULT_WINDOW`), confirmed on the filtered phase in `filter_validation.md`.
4. **The open problem is the $q^\* = q\_0$ quantisation, and it is common to both models.** A fix
   would deviate from the paper: for example, refine within the winning sector using the strips
   themselves, as Chao 2012 did with all 16 windows, but only on the 5 candidate strips of the
   sector. It is not implemented; it is listed in `optimizations.md` → Open.
