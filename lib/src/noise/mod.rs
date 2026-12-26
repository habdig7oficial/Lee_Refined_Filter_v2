//! Statistics of the multilook interferometric phase noise: the two pdfs used by the refined Lee
//! filter family, and the tables the sigma range and the MMSE need.
//!
//! For $L$ looks and coherence $\vert\rho\vert$ (with $\theta = 0$, the papers' assumption: the noise
//! statistics depend only on $\vert\rho\vert$ and $L$), write $\beta = \vert\rho\vert\cos\psi$, $\psi \in (-\pi, \pi]$.
//!
//! # Lee et al. (1994), any real $L > 0$ — [`Lee`]
//!
//! $$f\_L(\psi) = \frac{\Gamma(L+\frac12)\\,(1-\vert\rho\vert^2)^L\\,\beta}{2\sqrt\pi\\,\Gamma(L)\\,(1-\beta^2)^{L+\frac12}}
//!   {}+ \frac{(1-\vert\rho\vert^2)^L}{2\pi}\\;{}\_2F\_1\\!\big(L, 1; \tfrac12; \beta^2\big),$$
//!
//! used by Lee et al. (2020) and Chao et al. (2012). Evaluated without overflow for any $L$ (see
//! [`lee`]), unlike the R implementation the "Fast noise reduction" paper reports failing for
//! $L > 171$.
//!
//! # Gierull (2021), integer $L \ge 2$ — [`Gierull`]
//!
//! $$f\_L(\psi) = \frac{(1-\vert\rho\vert^2)^L}{2\pi\\,\Gamma(L)\\,(1-\beta^2)^{L+\frac12}} \Big\\{
//!   \sqrt\pi\\,\Gamma(L+\tfrac12)\\,\beta
//!   {}+ \frac{\Gamma(L-\frac12)}{\sqrt\pi}\Big[\sqrt{1-\beta^2} + 2(L-\tfrac12)\\,\beta\arcsin\beta\Big]
//!   {}+ \sum\_{k=1}^{L-1} \frac{(-1)^{k+1}}{2}\\,\frac{\Gamma(k-L+\frac12)\\,\Gamma(L-k)}{\Gamma(\frac32-L)}\\,
//!     \frac{1+(2k-1)\beta^2}{(1-\beta^2)^{k-L+\frac12}} \Big\\}$$
//!
//! the closed form used by De Borba et al. (2026), "Fast spatial denoising of InSAR
//! interferograms" (filter LInSARRFE). For integer $L$ it is **the same function** as Lee's.
//!
//! **Sign of the sum.** The paper prints $(-1)^k$. But
//! $\Gamma(k-L+\frac12)/\Gamma(\frac32-L) = \prod\_{i=1}^{k-1}(i+\frac12-L)$ is a product of $k-1$
//! negative factors ($i \le k-1 \le L-2$), so $(-1)^k$ makes every term of the sum negative and
//! the density negative (e.g. $f = -0.045$ at $L = 2$, $\psi = 2$, $\vert\rho\vert = 0.5$). With
//! $(-1)^{k+1}$ every term is $\ge 0$, which is what the authors' R code computes
//! (`abs` of the ratio), and it equals Lee's pdf to $\approx 10^{-15}$ (tested).
//!
//! # The two models side by side
//!
//! ![Lee vs Gierull](../../noise_pdf_compare.png)
//!
//! The "Fast noise reduction" paper's Fig. 3 setting: Lee at $L + 0.49$ (solid) against Gierull at
//! the rounded $L$ (dashed), $\vert\rho\vert = 0.7$. Per model: [`lee`] and [`gierull`]; the full
//! comparison is in `noise_models.md`.
//!
//! # Shapes and probability curves
//!
//! Each model's pdf $f(\psi)$ and its probability curve, the cumulative distribution
//! $F(\psi) = \int\_{-\pi}^{\psi} f$ ([`cdf`](table::cdf)), which rises from $0$ at $-\pi$ to $1$ at $\pi$. Left
//! panels: several $L$ at $\vert\rho\vert = 0.7$; right panels: $L = 8$ for several coherences. The dashed
//! lines at $F = 0.05$ and $0.95$ cross each curve at $\mp\psi\_\xi$ for $\xi = 0.9$, the phase limit the
//! [`NoiseTable`] stores.
//!
//! **Lee** — pdf and probability curve:
//!
//! ![Lee pdf shapes](../../noise_lee_shapes.png)
//!
//! ![Lee cumulative distribution](../../noise_lee_cdf.png)
//!
//! **Gierull** — pdf and probability curve:
//!
//! ![Gierull pdf shapes](../../noise_gierull_shapes.png)
//!
//! ![Gierull cumulative distribution](../../noise_gierull_cdf.png)
//!
//! # Choosing the statistics — [`NoiseConfig`]
//!
//! The filter only needs $\psi\_\xi(\vert\rho\vert)$ and $\sigma\_v^2(\vert\rho\vert)$. [`NoiseConfig`] picks the
//! distribution and whether a lookup table is used; **Lee with a lookup table is the default and the
//! recommended choice**. Lee without a table is the exact (slow) reference; Gierull, with or
//! without a table, is supported for reproducing LInSARRFE but **not recommended**
//! ([`NoiseConfig::warnings`]). See [`stats`].
//!
//! # Tables — [`NoiseTable`]
//!
//! The pdf is even, so the phase limit $\psi\_\xi$ of the sigma range,
//! $F(\psi\_\xi) - F(-\psi\_\xi) = 2\int\_0^{\psi\_\xi} f = \xi$, and the noise moments
//!
//! $$\bar\psi\_v = \int\_{-\psi\_\xi}^{\psi\_\xi} \psi f\\,d\psi = 0, \qquad
//!   \sigma\_v^2 = \int\_{-\psi\_\xi}^{\psi\_\xi} (\psi - \bar\psi\_v)^2 f\\,d\psi$$
//!
//! (Lee 2020 eqs. 4–5, as printed: no division by $\xi$; [`NoiseTable::build`] can normalise)
//! are tabulated once over $\vert\rho\vert$ per $(\text{model}, L, \xi)$, so the filter pays an $O(1)$
//! lookup per pixel instead of a root search and two integrals.

pub mod gierull;
pub mod lee;
pub mod quad;
pub mod precomputed;
pub mod stats;
pub mod table;
#[cfg(test)]
mod tests;

pub use gierull::Gierull;
pub use lee::Lee;
pub use stats::{Distribution, NoiseConfig, NoiseStats};
pub use table::{Interpolation, NoiseTable};

/// A pdf of the multilook interferometric phase difference, $\theta = 0$.
pub trait PhaseModel: Send + Sync {
    /// $f(\psi; \vert\rho\vert, L)$, $\psi \in [-\pi, \pi]$, $\vert\rho\vert \in [0, 1)$.
    fn pdf(&self, psi: f64, rho: f64) -> f64;
    /// Even part about $\frac{\pi}{2}$, $f\_e(\psi) = \frac12\big(f(\psi) + f(\pi - \psi)\big)$, $\psi \in [0, \frac{\pi}{2}]$:
    /// the total mass is $2\int\_0^\pi f = 4\int\_0^{\pi/2} f\_e$
    /// ([`total_mass`](table::total_mass)). The pdfs here are $f = f\_o + f\_e$ with $f\_o$ odd in
    /// $\beta = \vert\rho\vert\cos\psi$, and for $\beta \lt 0$ (the tail $\psi \gt \frac{\pi}{2}$) $f$ is the small
    /// difference of the two: a model can give $f\_e$ from its positive terms alone, so the
    /// mass does not inherit that cancellation. Default: the definition.
    fn pdf_even(&self, psi: f64, rho: f64) -> f64 {
        0.5 * (self.pdf(psi, rho) + self.pdf(core::f64::consts::PI - psi, rho))
    }
    /// Number of looks $L$.
    fn looks(&self) -> f64;
    /// Short name for reports.
    fn name(&self) -> String;
}

/// $\ln\Gamma(x)$ (nightly `f64::ln_gamma`), $x > 0$.
#[inline]
pub(crate) fn ln_gamma(x: f64) -> f64 {
    x.ln_gamma().0
}

/// $D(x) = \ln\dfrac{\Gamma(x + \frac12)}{\Gamma(x)}$, $x > 0$, accurate to a few ulp **of $D$**.
///
/// The difference `ln_gamma(x + 0.5) - ln_gamma(x)` loses $\epsilon\\,\vert\ln\Gamma(x)\vert$:
/// $\approx 10^{-13}$ at $x = 128$, $D \approx 2.4$, a $5 \cdot 10^{-14}$ relative bias on every value of the
/// Lee pdf (checked against a 60-digit mpmath reference). Instead, for $x \ge 20$ the
/// asymptotic series (from the Bernoulli-polynomial form of Stirling,
/// $B\_n(\frac12) = (2^{1-n} - 1)B\_n$)
///
/// $$D(x) \sim \tfrac12\ln x - \frac{1}{8x} + \frac{1}{192x^3} - \frac{1}{640x^5}
///   {}+ \frac{17}{14336x^7} - \frac{31}{18432x^9} + \frac{691}{180224x^{11}},$$
///
/// whose next term is below $10^{-17}$ there; below 20 the recurrence
/// $D(x) = D(x + n) - \ln\prod\_{k=0}^{n-1}\frac{x + k + \frac12}{x + k}$.
pub(crate) fn ln_gamma_half_ratio(x: f64) -> f64 {
    assert!(x > 0.0, "ln_gamma_half_ratio needs x > 0, got {x}");
    let (mut y, mut prod) = (x, 1.0f64);
    while y < 20.0 {
        prod *= (y + 0.5) / y;
        y += 1.0;
    }
    let u = 1.0 / (y * y);
    let s = (((((691.0 / 180224.0 * u - 31.0 / 18432.0) * u + 17.0 / 14336.0) * u - 1.0 / 640.0) * u + 1.0 / 192.0) * u - 0.125) / y;
    0.5 * y.ln() + s - prod.ln()
}
