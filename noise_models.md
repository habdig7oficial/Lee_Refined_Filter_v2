# Phase-noise models: Lee (hypergeometric) vs. Gierull

The sigma range and the MMSE of the refined Lee filter need, for every pixel, the phase limit
$\psi_\xi$ and the noise variance $\sigma_v^2$ of the multilook phase-difference pdf. Two forms of
that pdf are in use:

- **Lee et al. (1994).** Uses the Gauss hypergeometric ${}_2F_1$ and accepts any real number of
  looks $L$. Lee et al. (2020) and Chao et al. (2012) use it.
- **Gierull (2021).** A closed form for integer $L \ge 2$, used by De Borba et al. (2026), *Fast
  spatial denoising of InSAR interferograms* (`LeePapers/FastNoiseReduction.pdf`), filter
  LInSARRFE.

This document compares the two as implemented in `lib/src/noise`. Every number below is
reproduced by `cargo test -p lib noise`, `pytest binds/python/test/test_noise.py`,
`cargo bench -p app --bench noise` and `ASSETS_PREFIX=docs/noise cargo run --release -p docs --bin noise`.

## Summary

- **Same function for integer $L$.** For integer $L$ the two forms agree to $\le 6\cdot10^{-14}$ rad
  on $\psi_\xi$ wherever the density is not a far-tail value.
- **Lee is the safer default.** It handles any real $L$ and is accurate everywhere, including the
  tail. It is stable up to $L = 10^4$; the paper's R version failed above $L = 171$.
- **Gierull is faster per evaluation at small $L$.** It is 2–3.4× faster for $L \le 16$ and
  slower at large $L$ and high coherence. Its tail values are rounding noise (down to
  $-2.4\cdot10^{-14}$, i.e. negative densities) because its first term cancels the rest.
- **Rounding $L$ for Gierull changes the filter.** With $L = 3.49$ rounded to 3, $\psi_\xi$
  shifts by up to 0.14 rad and $\sigma_v^2$ by up to 21 %. The KL distance hides this: it is only
  $5\cdot10^{-3}$.
- **Speed no longer decides.** The filter now uses precomputed tables: 27 ns per pixel instead of
  159 µs for a root search plus integrals (about 5900×). Building a table takes 3–23 ms, once per
  image.
- **Errata:** the paper and its reference code contain 13 problems, 5 of which change formulas or
  numbers (the eq. 8 sign, the eq. 9 recurrence, the eq. 10 KL formula, one KL table value, and
  how $\psi_\xi$ relates to the per-pixel coherence). See [Errata](#errata-the-fast-noise-reduction-paper-and-its-reference-code).

**Recommendation:** use Lee by default. Use Gierull only to reproduce the LInSARRFE results,
with integer $L$.

## The two pdfs

With $\beta = \vert\rho\vert\cos\psi$ and $\theta = 0$:

$$f^{\text{Lee}}_L = \frac{\Gamma(L+\frac12)(1-\vert\rho\vert^2)^L\beta}{2\sqrt\pi\,\Gamma(L)(1-\beta^2)^{L+\frac12}}
  + \frac{(1-\vert\rho\vert^2)^L}{2\pi}\,{}_2F_1\big(L, 1; \tfrac12; \beta^2\big)$$

$$f^{\text{Gierull}}_L = \frac{(1-\vert\rho\vert^2)^L}{2\pi\Gamma(L)(1-\beta^2)^{L+\frac12}}\Big\{\sqrt\pi\,\Gamma(L+\tfrac12)\beta
  + \frac{\Gamma(L-\frac12)}{\sqrt\pi}\Big[\sqrt{1-\beta^2} + 2(L-\tfrac12)\beta\arcsin\beta\Big]
  + \sum_{k=1}^{L-1}\frac{(-1)^{k+1}}{2}\frac{\Gamma(k-L+\frac12)\Gamma(L-k)}{\Gamma(\frac32-L)}\frac{1+(2k-1)\beta^2}{(1-\beta^2)^{k-L+\frac12}}\Big\}$$

### How each is evaluated

**Lee** (`noise/lee.rs`).

- **Gamma functions:** in log scale, with $\ln\Gamma(L+\frac12) - \ln\Gamma(L)$ computed once per $L$.
- **${}_2F_1$, $\beta^2 < \frac12$:** its power series, summed multiplicatively with rescaling, so
  it never overflows.
- **${}_2F_1$, $\beta^2 \ge \frac12$, and the tail:** Gauss's connection formula. For this pdf it
  simplifies to
  $$f = A(\beta+\vert\beta\vert)(1-\beta^2)^{-L-\frac12} + \frac{B}{2L+1}\,{}_2F_1\big(L, 1; L+\tfrac32; 1-\beta^2\big),$$
  with $A = \frac{\Gamma(L+\frac12)(1-\vert\rho\vert^2)^L}{2\sqrt\pi\,\Gamma(L)}$ and
  $B = \frac{(1-\vert\rho\vert^2)^L}{2\pi}$. The two large terms of the direct form combine
  exactly, so for $\beta < 0$ there is **no cancellation**. The new series converges fast, and
  every regime needs $O(L)$ terms.

**Gierull** (`noise/gierull.rs`).

- **Form:** the log-gamma form of the authors' R code, with each term computed as one
  exponential.
- **Precomputed per $L$:** the $\psi$-independent gamma ratios of the sum, $O(L)$ numbers (the R
  code recomputes them for every point).
- **Accuracy:** $S_1 \propto \beta$ is negative in the tail and cancels against the positive
  terms. That is inherent to the formula.

## Validation

| check | result |
|---|---|
| $\int_{-\pi}^{\pi} f = 1$ ($L$ up to 1000, $\vert\rho\vert$ up to 0.995) | $< 10^{-9}$, both models |
| $\vert\rho\vert = 0$ | $1/(2\pi)$ exactly |
| $L = 1$ closed form (Lee 1994) | $\le 10^{-13}$ relative |
| Lee vs. SciPy `hyp2f1` (where SciPy's direct formula does not cancel) | $\le 10^{-11}$ relative |
| Gierull vs. a transcription of the authors' `gierull_base.R` | $\le 10^{-12}$ relative ($L \ge 3$) |
| Lee vs. Gierull, integer $L$ | $\le 10^{-12}(f + \vert S_1\vert)$, i.e. relative $10^{-12}$ without cancellation |
| KL table, against 40/160-digit mpmath | relative $\le 10^{-4}$ |
| Lee, $L$ up to $10^4$, $\vert\rho\vert$ up to 0.999 | finite and $\ge 0$ everywhere |

## Errata: the "Fast noise reduction" paper and its reference code

Found while implementing and validating the two models. **Paper** line numbers refer to
`MDPI_template/R3-FastNoiseInterferometricReduction.tex`; **code** paths are relative to the `IC`
folder. Every item was checked against the source; the "Evidence" lines name the test or
computation that shows it.

### Severity levels

| level | meaning |
|---|---|
| **A** | Changes a formula or a number; a reader implementing it as printed gets wrong results. |
| **B** | Method inconsistency; the paper is ambiguous or contradicts itself or its sources. |
| **C** | Wording only; the meaning is clear but the text is inaccurate. |
| **D** | In the reference code, not in the paper; matters only if that code produced the published results. |

### Overview

| ID | where | problem | level | our code |
|---|---|---|---|---|
| [A1](#a1-sign-of-the-sum-in-eq-8) | paper l. 529, 770 | eq. 8: $(-1)^k$ should be $(-1)^{k+1}$ (density becomes negative) | A | corrected |
| [A2](#a2-log-gamma-recurrence-eq-9) | paper l. 537 | eq. 9: the sum is missing $\ln\vert\cdot\vert$ | A | corrected |
| [A3](#a3-kl-distance-eq-10) | paper l. 640 | eq. 10: $f_Y(y)$ should be $f_Y(x)$ | A | corrected |
| [A4](#a4-kl-table-at-l--100) | paper l. 678 | Table 2: $5.8\cdot10^{-6}$ should be $6.003\cdot10^{-6}$ | A | — |
| [B1](#b1-psi_xi-once-per-image-vs-per-pixel-coherence) | paper l. 877, 914, 951 | $\psi_\xi$ "once per image" vs. coherence estimated per pixel | B | one table, lookup per pixel |
| [B2](#b2-which-idw-chao-2012-or-lee-2020) | paper l. 917–919 | algorithm uses Chao 2012's IDW (threshold, 13×13), text says Lee 2020 | B | Lee 2020 |
| [B3](#b3-mmse-uses-psi_z-instead-of-psi_c) | paper l. 893 | MMSE written with $\psi_z$ instead of the centre $\psi_c$ | B | $\psi_c$ (Step 5) |
| [B4](#b4-sigma_v2-called-circular) | paper l. 895–898 | $\sigma_v^2$ called "circular variance", formula is a plain truncated moment | B | as printed, `normalized` option |
| [C1](#c1-mean-minimum-square-error) | paper l. 891 | "Mean Minimum Square Error" | C | — |
| [C2](#c2-failure-above-l--171) | paper l. 648, 681 | failure for $L > 171$ attributed to the model, not to R | C | Lee works to $L = 10^4$ |
| [D1](#d1-r-gierull-code-wrong-for-l--2) | `tests/gierull/gierull_base.R` | density wrong for $L = 2$ (descending loop) | D | correct |
| [D2](#d2-linear-search-for-psi_xi-fails-at-high-coherence) | `Lee_Refined_Filter/.../filtragem_img_simulada.R` | linear search for $\psi_\xi$: biased, and fails ($\psi_\xi = \pi$) for $\vert\rho\vert \gtrsim 0.9$ | D | safeguarded Newton |
| [D3](#d3-one-fixed-coherence-for-the-whole-image) | same file, `exec` | one fixed $\vert\rho\vert = 0.7$ for every pixel | D | per-pixel coherence |

Items A1–A4 and B1 change meaning or numbers in the paper and should be fixed before
submission.

### A. Errors that change formulas or numbers

#### A1. Sign of the sum in eq. 8

- **Where:** paper l. 529 (eq. 8, the Gierull pdf), and again at l. 770 (the log-likelihood of the
  coherence estimator, which reuses eq. 8).
- **Printed:** $\displaystyle\sum_{k=1}^{L-1}\frac{(-1)^k}{2}\frac{\Gamma(k-L+\frac12)\Gamma(L-k)}{\Gamma(\frac32-L)}\cdots$
- **Correct:** $\displaystyle\sum_{k=1}^{L-1}\frac{(-1)^{k+1}}{2}\frac{\Gamma(k-L+\frac12)\Gamma(L-k)}{\Gamma(\frac32-L)}\cdots$
- **Why:** $\frac{\Gamma(k-L+\frac12)}{\Gamma(\frac32-L)} = \prod_{i=1}^{k-1}\big(i+\frac12-L\big)$ has $k-1$
  factors, all negative ($i \le L-2$), so its sign is $(-1)^{k-1}$. With $(-1)^k$ every term of the
  sum is negative; with $(-1)^{k+1}$ every term is positive.
- **Evidence:** as printed, $f = -0.045$ at $L = 2$, $\psi = 2$, $\vert\rho\vert = 0.5$ (a negative
  density). Corrected, it equals the Lee pdf to about $10^{-15}$ for every integer $L$ tested
  (`lee_equals_gierull_for_integer_looks`). The authors' R code already computes the correct
  version (it uses `abs` of the ratio and $(-1)^{i+1}(-1)^{i-1} = +1$), so only the printed formula
  is wrong.
- **Impact:** anyone implementing eq. 8 or the l. 770 log-likelihood as printed gets negative
  densities, and the estimator would take the logarithm of negative numbers.

#### A2. Log-gamma recurrence, eq. 9

- **Where:** paper l. 537.
- **Printed:** $\displaystyle\log\frac{\Gamma(x+k)}{\Gamma(x+1)} = \sum_{i=1}^{k-1}(x+k-i)$
- **Correct:** $\displaystyle\log\Big\vert\frac{\Gamma(x+k)}{\Gamma(x+1)}\Big\vert = \sum_{i=1}^{k-1}\ln\vert x+k-i\vert$,
  with $x = \frac12 - L$; the sign, $(-1)^{k-1}$, is handled separately (see A1).
- **Why:** $\frac{\Gamma(x+k)}{\Gamma(x+1)} = \prod_{i=1}^{k-1}(x+k-i)$, so its logarithm is the sum of
  the logarithms. The absolute value is needed because every factor is negative for
  $x = \frac12 - L$.
- **Evidence:** the R code computes `log(abs(vet[i]))`, i.e. the corrected form.

#### A3. KL distance, eq. 10

- **Where:** paper l. 640.
- **Printed:** $\frac12\int\big(f_X(x) - f_Y(y)\big)\log\frac{f_X(x)}{f_Y(x)}\,dx$
- **Correct:** $\frac12\int\big(f_X(x) - f_Y(x)\big)\log\frac{f_X(x)}{f_Y(x)}\,dx$ (one variable throughout).
- **Impact:** a typo, but it makes the integrand ill-defined as printed.

#### A4. KL table at $L = 100$

- **Where:** paper l. 678 (Table 2, $\vert\rho\vert = 0.7$, $\theta = 0$).
- **Printed:** $5.8\cdot10^{-6}$. **Correct:** $6.003\cdot10^{-6}$.
- **Evidence:** our implementation and an independent arbitrary-precision computation (mpmath,
  40 digits) agree to 6 digits (`paper_kl_table`, `test_kl_matches_high_precision`). The other
  entries agree with the paper to its last printed digit:

  | $L$ | printed | computed |
  |---|---|---|
  | 3 | 0.0054 | $5.350\cdot10^{-3}$ |
  | 10 | 0.0006 | $5.98\cdot10^{-4}$ |
  | 20 | 0.0002 | $1.50\cdot10^{-4}$ |
  | 50 | $2.4\cdot10^{-5}$ | $2.40\cdot10^{-5}$ |
  | **100** | **$5.8\cdot10^{-6}$** | **$6.003\cdot10^{-6}$** |
  | 170 | $2.1\cdot10^{-6}$ | $2.077\cdot10^{-6}$ (160-digit mpmath) |

- **Likely cause:** precision loss in R's `hyp2f1` near $L \approx 171$ (see C2).

### B. Method inconsistencies

#### B1. $\psi_\xi$ once per image vs. per-pixel coherence

- **Where:** paper l. 877 ("the phase limit can be computed only once for the entire image"),
  l. 914 (the algorithm computes $\psi_\xi$ before the per-pixel loop) and l. 951 ($\vert\rho_c\vert$
  is estimated "at each image pixel by maximum likelihood").
- **Problem:** $\psi_\xi$ depends on $\vert\rho_c\vert$ (and $L$). It can be computed once per image
  only if one coherence value is used for the whole image, and the paper does not say which. If
  the per-pixel coherence is used, $\psi_\xi$ differs per pixel and cannot be computed once.
- **Source:** Chao et al. (2012) itself recomputes the noise statistics as a table against
  coherence ("a new table of phase noise standard deviation $\sigma_v$ versus coherence").
- **Suggested wording:** "$\psi_\xi$ and $\sigma_v^2$ depend only on $\vert\rho_c\vert$, $L$ and $\xi$;
  they are computed once per coherence value (tabulated over $\vert\rho_c\vert$) and looked up
  for each pixel."
- **Our code:** exactly that (`NoiseTable`).

#### B2. Which IDW: Chao 2012 or Lee 2020

- **Where:** paper l. 917–919 (algorithm) vs. the text, which builds on the enhanced refined
  filter of Lee et al. (2020).
- **Problem:** the algorithm applies the IDW only when $\vert\langle e^{j\psi}\rangle\vert < \epsilon_{th}$,
  over a 13×13 window, which is Chao et al. (2012). Lee et al. (2020) apply the IDW to every pixel,
  over 11×11, with the improved weights and no threshold.
- **Our code:** Lee 2020 (`model/vieira/refine.rs`).

#### B3. MMSE uses $\psi_z$ instead of $\psi_c$

- **Where:** paper l. 893, $\hat\psi_x = \bar\psi'_z + b(\psi_z - \bar\psi'_z)$.
- **Problem:** in an MMSE (Lee 1980) filter, the term in parentheses is the **centre pixel** being
  filtered, here $\psi_c$ after the 3×3 revision, not a window pixel $\psi_z$. Lee 2020 eq. 6 uses
  the same loose notation.
- **Our code (Step 5):** $\hat\psi_x = \bar\psi'_z + b(\psi_c - \bar\psi'_z)$.

#### B4. $\sigma_v^2$ called "circular"

- **Where:** paper l. 895–898.
- **Problem:** the text calls $\bar\psi_v$ and $\sigma_v^2$ the "circular mean and variance of the
  noise", but the formulas are the ordinary moments over $[-\psi_\xi, \psi_\xi]$. They are also not
  normalised by $\xi$, so $\sigma_v^2$ is the truncated second moment rather than the variance of the
  truncated distribution: it is 10 % smaller at $\xi = 0.9$ (the normalised value is $1/\xi$, about 11 %, larger).
- **Our code:** as printed by default; `NoiseTable::build(…, normalized = true)` divides by $\xi$.

### C. Wording

#### C1. "Mean Minimum Square Error"

- **Where:** paper l. 891. **Correct:** "Minimum Mean Square Error (MMSE)".

#### C2. Failure above $L = 171$

- **Where:** paper l. 648 and the note under Table 2 (l. 681): "an error occurs in model (7)
  for $L > 171$".
- **Problem:** this is a limitation of the R implementation (`gamma` overflows at
  $\Gamma(171.6) \approx 1.8\cdot10^{308}$, and `hyp2f1` loses precision), not of the Lee model.
  Evaluated in log scale with the connection formula, the Lee pdf is finite, non-negative and
  normalised up to $L = 10^4$ (`lee_is_stable_for_large_looks_and_coherence`).
- **Suggested wording:** "…the direct evaluation of (7) in R fails for $L > 171$ (overflow of the
  gamma function)".

### D. Reference code (not the paper)

#### D1. R Gierull code wrong for $L = 2$

- **Where:** `tests/gierull/gierull_base.R`, `for (i in 2:(param[3] - 1))`.
- **Problem:** for $L = 2$ this is `2:1`, which in R counts **down** (2, then 1) and overwrites
  `vet[1] = 1` with $\frac12 - L = -1.5$. The $k = 1$ term is multiplied by 1.5 instead of 1, the
  value of the empty gamma-ratio product.
- **Evidence:** `test_authors_r_code_is_wrong_for_two_looks` (a line-by-line transcription of
  the R code differs from the Lee pdf by more than $10^{-2}$ at $L = 2$).
- **Not affected:** the C++ port `Lee_Refined_Filter/src/lib/gierull.hpp`, whose loop adds
  `log(i)` after each term, so the $k = 1$ term uses the empty product (checked by reading the
  code, not run).
- **Fix:** `for (i in seq_len(param[3] - 1)[-1])`, or handle $L = 2$ separately.

#### D2. Linear search for $\psi_\xi$ fails at high coherence

- **Where:** `Lee_Refined_Filter/src/tests/first_integral_pass/filtragem_img_simulada.R`, with
  `places <- 3`, i.e. step and tolerance `v = 0.001`:
  ```r
  dm <- seq(0, pi, v)
  for (d in 1:length(dm)) {
    estimated_value <- integral_func(dm[d])           # G(psi)
    if (abs(estimated_value - integral) < tolerance) { psi_epsilon <- dm[d]; break }
  }                                                   # never breaks: psi_epsilon stays pi
  ```
- **Problems:**
  1. **Bias:** it approaches from below and accepts the first point within the tolerance, so
     $\psi_\xi$ is always too small, by up to $v / (2 f(\psi_\xi))$.
  2. **Failure:** one step changes $G$ by about $2 f(\psi_\xi)\,v$, but the acceptance band is
     $2v$ wide. Once $f(\psi_\xi) > 1$ the search can jump over the band, never stop, and leave
     $\psi_\xi = \pi$, which includes every pixel and silently disables the sigma filter.
  3. **Cost:** one integral per step, up to 3142.
- **Evidence:** the search reproduced with our pdf, $L = 16$, $\xi = 0.9$:

  | $\vert\rho\vert$ | true $\psi_\xi$ | R search | error | integrals |
  |---|---|---|---|---|
  | 0.3 | 1.110342 | 1.106000 | $-4.3\cdot10^{-3}$ rad | 1107 |
  | 0.7 | 0.310453 | 0.310000 | $-4.5\cdot10^{-4}$ rad | 311 |
  | 0.9 | 0.145539 | **3.141593** | **+3.0 rad** | 3142 |
  | 0.95 | 0.098581 | **3.141593** | **+3.0 rad** | 3142 |
  | 0.99 | 0.042681 | **3.141593** | **+3.1 rad** | 3142 |

- **Fix:** a root finder, e.g.
  `uniroot(function(l) integral_func(l) - xi, c(0, pi), tol = 1e-10)$root` (10–15 integrals,
  cannot skip the root).
- **Our code:** safeguarded Newton on $G$ (bisection fallback on $[0, \pi]$), tolerance
  $10^{-13}$, stored in the table.
- **Relevance:** the paper does not prescribe this search (it only says "computed numerically",
  l. 872). It matters only if the published results were computed with it at high coherence.

#### D3. One fixed coherence for the whole image

- **Where:** same file, `exec`:
  `LInSARRFE(phi_raster_noisy, map.coherence, param = c(r = 0.7, theta = 0, L = 16), …)`.
- **Problem:** a coherence map is passed, but $\psi_\xi$ and $\sigma_v^2$ are computed from the
  fixed `r = 0.7` for every pixel. With 0.7 the linear search happens to succeed (D2), which may
  be why its failure went unnoticed. This is also one possible reading of B1.
- **Our code:** per-pixel coherence through the table.

## Comparison

### The pdfs (the paper's Fig. 3 setting)

![pdf comparison](docs/noise/noise_pdf_compare.png)

### Shapes and probability curves of each model

The pdf $f(\psi)$ (top) and the cumulative distribution $F(\psi) = \int_{-\pi}^{\psi} f$ (bottom), which
rises from 0 to 1. Left: several $L$ at $\vert\rho\vert = 0.7$. Right: $L = 8$ for several coherences. The
dashed lines at $F = 0.05$ and $F = 0.95$ cross each curve at $\mp\psi_\xi$ for $\xi = 0.9$, which is the
phase limit the tables store.

![Lee shapes](docs/noise/noise_lee_shapes.png)
![Lee CDF](docs/noise/noise_lee_cdf.png)
![Gierull shapes](docs/noise/noise_gierull_shapes.png)
![Gierull CDF](docs/noise/noise_gierull_cdf.png)

### Integer $L$: the same tables

$\psi_\xi(\vert\rho\vert)$ at $\xi = 0.9$; Lee is drawn as lines and Gierull as dots:

![psi_xi](docs/noise/noise_psi_xi.png)

| $L$ | max $\vert\Delta\psi_\xi\vert$ (rad) | max rel. $\vert\Delta\sigma_v^2\vert$ |
|---|---|---|
| 2 | $4.0\cdot10^{-15}$ | $7.0\cdot10^{-15}$ |
| 4 | $4.4\cdot10^{-15}$ | $1.2\cdot10^{-14}$ |
| 8 | $1.2\cdot10^{-14}$ | $4.7\cdot10^{-14}$ |
| 16 | $2.2\cdot10^{-14}$ | $4.3\cdot10^{-14}$ |
| 32 | $6.2\cdot10^{-14}$ | $4.9\cdot10^{-13}$ |

### Non-integer $L$: what rounding does to the filter

The paper compares Lee at $L + 0.49$ with Gierull at $L$ (the worst rounding case). The KL
distance is small, but the filter parameters move noticeably at low $L$:

![non-integer difference](docs/noise/noise_noninteger_diff.png)

| $L$ (Lee / Gierull) | max $\vert\Delta\psi_\xi\vert$ (rad) | at $\vert\rho\vert$ | max rel. $\vert\Delta\sigma_v^2\vert$ |
|---|---|---|---|
| 3.49 / 3 | 0.140 | 0.51 | 21.2 % |
| 5.49 / 5 | 0.082 | 0.40 | 11.8 % |
| 8.49 / 8 | 0.051 | 0.32 | 7.1 % |
| 16.49 / 16 | 0.025 | 0.23 | 3.4 % |
| 32.49 / 32 | 0.012 | 0.16 | 1.7 % |

### KL distance vs. $L$

![KL](docs/noise/noise_kl.png)

For large $L$ the distance becomes independent of $\vert\rho\vert$ and falls as about $6/L^2$:

| $L$ | $\vert\rho\vert = 0.3$ | $\vert\rho\vert = 0.7$ | $\vert\rho\vert = 0.9$ |
|---|---|---|---|
| 3 | $1.33\cdot10^{-3}$ | $5.35\cdot10^{-3}$ | $6.51\cdot10^{-3}$ |
| 10 | $3.18\cdot10^{-4}$ | $5.98\cdot10^{-4}$ | $6.00\cdot10^{-4}$ |
| 100 | $6.00\cdot10^{-6}$ | $6.00\cdot10^{-6}$ | $6.00\cdot10^{-6}$ |
| 170 | $2.08\cdot10^{-6}$ | $2.08\cdot10^{-6}$ | $2.08\cdot10^{-6}$ |
| 500 | $2.40\cdot10^{-7}$ | $2.40\cdot10^{-7}$ | $2.40\cdot10^{-7}$ |
| 1000 | $6.0\cdot10^{-8}$ | $6.1\cdot10^{-8}$ | $6.0\cdot10^{-8}$ |

$L > 171$ is where the paper's R implementation of the Lee model failed.

### Tail accuracy ($\beta < 0$)

The true tail is computed with Lee (no cancellation). Gierull's tail values are rounding noise
once the true density falls below about $10^{-14}$:

| $\vert\rho\vert$ | $L$ | max $\vert$Gierull − Lee$\vert$ | max true tail | min Gierull |
|---|---|---|---|---|
| 0.7 | 16 | $4.8\cdot10^{-15}$ | $3.3\cdot10^{-6}$ | $1.9\cdot10^{-7}$ |
| 0.9 | 16 | $9.7\cdot10^{-15}$ | $4.5\cdot10^{-13}$ | $1.8\cdot10^{-14}$ |
| 0.95 | 32 | $1.1\cdot10^{-14}$ | $7.0\cdot10^{-34}$ | $-8.9\cdot10^{-16}$ |
| 0.99 | 64 | $2.4\cdot10^{-14}$ | $2.1\cdot10^{-110}$ | $-2.4\cdot10^{-14}$ |
| 0.99 | 500 | $2.9\cdot10^{-11}$ | $0$ (underflow) | $\approx 0$ |

For $\psi_\xi$ and $\sigma_v^2$ this does not matter (the tables agree to $10^{-13}$). It does
matter for anything that takes $\ln f$, such as a maximum-likelihood coherence estimator: there
a negative or noisy tail breaks the log-likelihood.

### Speed (Criterion, Apple silicon)

Both implementations precompute everything that depends only on $L$.

| 1000 pdf evaluations | Lee | Gierull |
|---|---|---|
| $\vert\rho\vert = 0.7$, $L = 4$ | 133 µs | **39 µs** |
| $\vert\rho\vert = 0.7$, $L = 16$ | 168 µs | **73 µs** |
| $\vert\rho\vert = 0.95$, $L = 16$ | 105 µs | **74 µs** |
| $\vert\rho\vert = 0.99$, $L = 64$ | **126 µs** | 193 µs |
| $\vert\rho\vert = 0.7$, $L = 170$ | **355 µs** | 457 µs |

| table build ($n = 256$, $\xi = 0.9$, parallel) | Lee | Gierull |
|---|---|---|
| $L = 4$ | 6.7 ms | **3.4 ms** |
| $L = 16$ | 8.9 ms | **7.3 ms** |
| $L = 64$ | **14.1 ms** | 23.2 ms |

| per pixel: $(\psi_\xi, \sigma_v^2)$ | time |
|---|---|
| table lookup (both models) | **27 ns** |
| root search + 2 integrals (as the R reference filter) | 159 µs |

The LInSARRFE speedup reported in the paper (about 89 % less time than Refined Lee) comes from
evaluating the pdf for every pixel. With tables, the choice of model only changes a one-off cost
of a few milliseconds.

## Tables (`noise/table.rs`)

- **$\psi_\xi$:** solves $2\int_0^{\psi_\xi} f = \xi$ by safeguarded Newton (Gauss–Kronrod 7–15
  quadrature, tolerance $10^{-13}$). The R reference uses a fixed-step linear search instead.
- **$\sigma_v^2$:** $2\int_0^{\psi_\xi}\psi^2 f$, exactly as printed in Lee 2020 eq. 4 (no division
  by $\xi$). The `normalized` option divides by $\xi$, giving the variance of the truncated
  distribution (about 11 % larger at $\xi = 0.9$).
- **$\bar\psi_v$:** $0$ by symmetry.
- **Grid:** uniform in the coherence angle, $\vert\rho\vert = \sin\varphi$, with 256 intervals up
  to $\vert\rho\vert = 0.999$, plus 2 extra nodes beyond each end. Values in between come from a
  monotone cubic (central slopes with the Fritsch–Carlson limiter).
- **Interpolation error:** $\le 10^{-6}$ rad on $\psi_\xi$ and $\le 10^{-5}$ relative on
  $\sigma_v^2$ (tested at the interval midpoints).
- **Coherence input:** the tables are indexed by $\vert\rho\vert$, so a coherence map plugs in
  directly. A maximum-likelihood $\vert\rho\vert$ estimator (as in the "Fast noise reduction"
  paper) is a later step, generic over both models.

The raw tables for $L = 2, 4, 8, 16, 32$ are in `docs/noise/noise_tables.csv`.
