//! $\psi\_\xi(\vert\rho\vert)$ and $\sigma\_v^2(\vert\rho\vert)$ tables for the sigma range and the MMSE.
//!
//! ![psi_xi for Lee and Gierull](../../../noise_psi_xi.png)
//!
//! $\psi\_\xi(\vert\rho\vert)$ at $\xi = 0.9$ for integer $L$: Lee (lines) and Gierull (dots) give the same
//! table.
//!
//! # Per point (the "direct" functions, also the reference for the tables)
//!
//! * [`psi_xi`]: the pdf is even, so $G(\psi) = 2\int\_0^\psi f$ and $\psi\_\xi$ solves $G(\psi\_\xi) = \xi$.
//!   Newton steps ($G^\prime = 2f$) safeguarded by bisection on the bracket $[0, \pi]$, until
//!   $\vert G - \xi\vert \lt  10^{-13}$. (The R reference does a linear search with a fixed step.)
//! * [`sigma_v2`]: $\sigma\_v^2 = 2\int\_0^{\psi\_\xi}\psi^2 f$, as printed in Lee 2020 eq. 4; with
//!   `normalized` it is divided by $\xi$, the variance of the truncated distribution.
//!   $\bar\psi\_v = 0$ exactly by symmetry.
//!
//! # Table
//!
//! [`NoiseTable::build`] solves both on the grid
//!
//! $$\vert\rho\vert\_i = \sin\varphi\_i, \qquad \varphi\_i = \frac{i}{n}\arcsin\rho\_{max}, \quad i = 0..n, \qquad \rho\_{max} = 0.999,$$
//!
//! uniform in the coherence angle $\varphi$. It is dense near 1, where $\psi\_\xi$ falls steeply, and
//! $\psi\_\xi$ is close to linear in $\varphi$ at both ends ($\propto \varphi$ near $\rho = 0$,
//! $\propto \sqrt{1-\rho^2} = \cos\varphi$ near 1), which keeps the interpolation error small.
//! A lookup maps $\vert\rho\vert$ back to the fractional index $t = n \arcsin\vert\rho\vert / \arcsin\rho\_{max}$ (no
//! search) and interpolates with a monotone cubic Hermite (fourth-order central slopes + Fritsch–Carlson
//! limiter, see `Pchip::new`), so the table stays monotone like the true curves.
//! $\vert\rho\vert > \rho\_{max}$ is clamped to $\rho\_{max}$. Two extra nodes are solved beyond each end
//! (below 0 at negative $\rho$: the pdf formula is analytic in $\rho$, a negative $\rho$ being the
//! same density shifted by $\pi$), so the end intervals in use have two-sided slopes.
//!
//! # Grid size
//!
//! The error of the interpolant falls as $n^{-4}$ (16× per doubling of $n$) down to the accuracy of
//! the direct solves ($\approx 7 \cdot 10^{-13}$ rad). Worst case over 5 points per interval
//! ($u = 0.2, \frac13, \frac12, \frac23, 0.8$), against direct solves, $\xi = 0.9$, the largest over Lee
//! $L \in \\{1, 4, 16\\}$ and Gierull $L = 8$ (`table_error_vs_n`):
//!
//! | $n$ | $\max\vert\Delta\psi\_\xi\vert$ (rad) | $\max\vert\Delta\sigma\_v^2\vert / \sigma\_v^2$ | build (Lee, $L = 16$) |
//! |---|---|---|---|
//! | 256 ($f\_{32}$ GPU) | $5.5 \cdot 10^{-8}$ | $3.7 \cdot 10^{-8}$ | 10 ms |
//! | 512 | $3.3 \cdot 10^{-9}$ | $2.5 \cdot 10^{-9}$ | 19 ms |
//! | **1024** (default) | $2.1 \cdot 10^{-10}$ | $1.6 \cdot 10^{-10}$ | 38 ms |
//! | 2048 | $1.3 \cdot 10^{-11}$ | $1.0 \cdot 10^{-11}$ | 78 ms |
//! | 4096 | $8.7 \cdot 10^{-13}$ | $2.4 \cdot 10^{-12}$ | 147 ms |
//!
//! The largest errors are at large $L$ (the steepest $\psi\_\xi$); $L = 1$ is about 200× lower. The
//! build time grows as $n$ and with $L$ ($L = 1$: 6–80 ms).
//!
//! History: the first tables had $n = 256$ and second-order slopes $\frac{y\_{i+1} - y\_{i-1}}{2}$, an
//! $O(n^{-3})$ error that vanishes at the interval midpoints, where it was measured
//! ($10^{-6}$ rad there; $\approx 4 \cdot 10^{-6}$ at $u \approx \frac13$ for $L = 16$). A grid
//! $\rho = \rho\_{max}\sin(\frac{\pi}{2}\frac{i}{n})$, flat at its last node, was worse still.
//!
//! [`NoiseTable::DEFAULT_N`] $= 1024$ is the default of the CPU and of the GPU in double-$f\_{32}$;
//! the GPU in plain $f\_{32}$ resolves only $\approx 2.4 \cdot 10^{-7}$ rad near $\pi$ (one ulp), so it
//! defaults to [`NoiseTable::GPU_F32_N`] $= 256$, whose error is already below that
//! ([`NoiseConfig::resolved_table_size`](super::NoiseConfig::resolved_table_size)).

use super::{quad::integrate, PhaseModel};
use core::f64::consts::PI;
use rayon::prelude::*;

/// Absolute / relative tolerances of the table integrals.
const EPS_ABS: f64 = 1e-15;
const EPS_REL: f64 = 1e-12;

/// $G(\psi) = 2\int\_0^\psi f$.
pub fn central_mass(model: &dyn PhaseModel, rho: f64, psi: f64) -> f64 {
    2.0 * integrate(|x| model.pdf(x, rho), 0.0, psi, EPS_ABS, EPS_REL).0
}

/// Cumulative distribution $F(\psi) = \int\_{-\pi}^{\psi} f$, $\psi \in [-\pi, \pi]$: rises from $0$ to
/// $1$. The pdf is even, so $F(\psi) = \frac12 + \frac12\,\mathrm{sign}(\psi)\,G(\vert\psi\vert)$ with the central
/// mass $G$ ([`central_mass`]), and $F(\psi\_\xi) - F(-\psi\_\xi) = G(\psi\_\xi) = \xi$.
pub fn cdf(model: &dyn PhaseModel, rho: f64, psi: f64) -> f64 {
    let psi = psi.clamp(-PI, PI);
    let half = 0.5 * central_mass(model, rho, psi.abs());
    (if psi >= 0.0 { 0.5 + half } else { 0.5 - half }).clamp(0.0, 1.0)
}

/// Phase limit $\psi\_\xi$: $2\int\_0^{\psi\_\xi} f = \xi$, $0 \lt  \xi \le 1$.
pub fn psi_xi(model: &dyn PhaseModel, rho: f64, xi: f64) -> f64 {
    assert!(xi > 0.0 && xi <= 1.0, "xi must be in (0, 1], got {xi}");
    if xi == 1.0 {
        return PI;
    }
    let (mut lo, mut hi) = (0.0, PI);
    let mut x = xi * PI; // exact for rho = 0 (uniform)
    for _ in 0..200 {
        let g = central_mass(model, rho, x) - xi;
        if g.abs() < 1e-13 {
            return x;
        }
        if g > 0.0 { hi = x } else { lo = x }
        let d = 2.0 * model.pdf(x, rho);
        let newton = x - g / d;
        x = if d > 0.0 && newton > lo && newton < hi { newton } else { 0.5 * (lo + hi) };
        if hi - lo < 1e-15 {
            return x;
        }
    }
    x
}

/// $\sigma\_v^2 = \int\_{-\psi\_\xi}^{\psi\_\xi}\psi^2 f\\,d\psi$ (divided by $\xi$ if `normalized`).
pub fn sigma_v2(model: &dyn PhaseModel, rho: f64, psi_xi: f64, xi: f64, normalized: bool) -> f64 {
    let m2 = 2.0 * integrate(|x| x * x * model.pdf(x, rho), 0.0, psi_xi, EPS_ABS, EPS_REL).0;
    if normalized { m2 / xi } else { m2 }
}

/// Symmetrised Kullback–Leibler distance of the "Fast noise reduction" paper,
/// $d\_{KL}(f, g) = \frac12\int\_{-\pi}^{\pi}(f - g)\ln\frac{f}{g}$, at coherence `rho`. Points where
/// either density underflows to 0 contribute 0.
pub fn kl_distance(f: &dyn PhaseModel, g: &dyn PhaseModel, rho: f64) -> f64 {
    let h = |x: f64| {
        let (a, b) = (f.pdf(x, rho), g.pdf(x, rho));
        if a > 0.0 && b > 0.0 { (a - b) * (a / b).ln() } else { 0.0 }
    };
    // even integrand: 1/2 * 2 * \int_0^\pi
    integrate(h, 0.0, PI, 1e-18, 1e-10).0
}

/// Monotone cubic Hermite interpolant on the integer abscissae $0..n$ (see [`Pchip::new`]).
#[derive(Clone, Debug)]
struct Pchip {
    y: Vec<f64>,
    d: Vec<f64>,
}

impl Pchip {
    /// Fourth-order central-difference slopes
    /// $d\_i = \frac{-y\_{i+2} + 8 y\_{i+1} - 8 y\_{i-1} + y\_{i-2}}{12}$ (second order next to the ends,
    /// one-sided second order at them), then the Fritsch–Carlson monotonicity limiter: $d\_i = 0$ at
    /// a local extremum, and on each interval with secant $s\_i$, if $\alpha^2 + \beta^2 > 9$
    /// ($\alpha = d\_i/s\_i$, $\beta = d\_{i+1}/s\_i$) both slopes are scaled by $3/\sqrt{\alpha^2+\beta^2}$. The
    /// result is monotone wherever the data are, and fourth-order accurate where the limiter is
    /// inactive: the Hermite cubic with exact slopes errs by $O(h^4)$, a slope error $\delta d$ adds
    /// $h\_{10}(u)\,\delta d\_i + h\_{11}(u)\,\delta d\_{i+1}$, which is $O(h^3)$ for second-order slopes (largest
    /// at $u \approx \frac13, \frac23$; it cancels at the midpoint) and $O(h^5)$ for fourth-order ones.
    /// (The harmonic-mean slopes of classic PCHIP are only first order.)
    fn new(y: Vec<f64>) -> Self {
        let n = y.len();
        let s: Vec<f64> = y.windows(2).map(|w| w[1] - w[0]).collect();
        let mut d = vec![0.0; n];
        if n == 2 {
            d = vec![s[0], s[0]];
        } else if n > 2 {
            d[0] = (-3.0 * y[0] + 4.0 * y[1] - y[2]) / 2.0;
            d[n - 1] = (3.0 * y[n - 1] - 4.0 * y[n - 2] + y[n - 3]) / 2.0;
            for i in 1..n - 1 {
                d[i] = if s[i - 1] * s[i] <= 0.0 {
                    0.0
                } else if i >= 2 && i + 2 < n {
                    (-y[i + 2] + 8.0 * y[i + 1] - 8.0 * y[i - 1] + y[i - 2]) / 12.0
                } else {
                    (y[i + 1] - y[i - 1]) / 2.0
                };
            }
            for i in 0..n - 1 {
                if s[i] == 0.0 {
                    d[i] = 0.0;
                    d[i + 1] = 0.0;
                    continue;
                }
                // a slope pointing against its secant breaks monotonicity
                if d[i] * s[i] < 0.0 { d[i] = 0.0; }
                if d[i + 1] * s[i] < 0.0 { d[i + 1] = 0.0; }
                let (a, b) = (d[i] / s[i], d[i + 1] / s[i]);
                let r = a * a + b * b;
                if r > 9.0 {
                    let k = 3.0 / r.sqrt();
                    d[i] = k * a * s[i];
                    d[i + 1] = k * b * s[i];
                }
            }
        }
        Self { y, d }
    }

    fn eval(&self, t: f64) -> f64 {
        let n = self.y.len() - 1;
        let t = t.clamp(0.0, n as f64);
        let i = (t as usize).min(n.saturating_sub(1));
        let u = t - i as f64;
        let (h00, h10, h01, h11) = (
            (1.0 + 2.0 * u) * (1.0 - u) * (1.0 - u),
            u * (1.0 - u) * (1.0 - u),
            u * u * (3.0 - 2.0 * u),
            u * u * (u - 1.0),
        );
        h00 * self.y[i] + h10 * self.d[i] + h01 * self.y[i + 1] + h11 * self.d[i + 1]
    }
}

/// $\psi\_\xi$ and $\sigma\_v^2$ over $\vert\rho\vert$ for one (model, $L$, $\xi$). See the [module docs](self).
#[derive(Clone, Debug)]
pub struct NoiseTable {
    name: String,
    xi: f64,
    normalized: bool,
    rho_max: f64,
    n: usize,
    psi: Pchip,
    sig: Pchip,
}

impl NoiseTable {
    /// Default grid intervals $n$ (CPU, GPU in double-$f\_{32}$); see [Grid size](self#grid-size).
    pub const DEFAULT_N: usize = 1024;
    /// Default grid intervals for the GPU in plain $f\_{32}$, which cannot resolve a finer table.
    pub const GPU_F32_N: usize = 256;
    /// Largest tabulated coherence (lookups are clamped to it).
    pub const RHO_MAX: f64 = 0.999;
    /// Nodes solved beyond each end ($\rho \lt  0$ and $\rho > \rho\_{max}$), only to give the end
    /// intervals two-sided slopes.
    const EXTRA: usize = 2;

    /// Tabulates `model` for proportion `xi` on the default grid, in parallel.
    pub fn build(model: &dyn PhaseModel, xi: f64, normalized: bool) -> Self {
        Self::build_with(model, xi, normalized, Self::DEFAULT_N)
    }

    /// [`build`](Self::build) with `n` grid intervals.
    pub fn build_with(model: &dyn PhaseModel, xi: f64, normalized: bool, n: usize) -> Self {
        assert!(n >= 2, "need at least 2 grid intervals");
        let rho_max = Self::RHO_MAX;
        let phi_max = rho_max.asin();
        // EXTRA nodes beyond each end (phi in (-pi/2, pi/2)), so the first and last intervals in
        // use have two-sided slopes instead of a one-sided end formula. Below 0 the pdf formula is
        // evaluated at negative rho (the same density shifted by pi): psi_xi is analytic in rho.
        let e = Self::EXTRA as i64;
        let pts: Vec<(f64, f64)> = (-e..=n as i64 + e)
            .into_par_iter()
            .map(|i| {
                let rho = (phi_max * i as f64 / n as f64).sin();
                let p = psi_xi(model, rho, xi);
                (p, sigma_v2(model, rho, p, xi, normalized))
            })
            .collect();
        let (psi, sig): (Vec<f64>, Vec<f64>) = pts.into_iter().unzip();
        Self { name: model.name(), xi, normalized, rho_max, n, psi: Pchip::new(psi), sig: Pchip::new(sig) }
    }

    /// Fractional grid index of $\vert\rho\vert$ (clamped to $[0, \rho\_{max}]$).
    #[inline]
    fn t(&self, rho: f64) -> f64 {
        rho.abs().min(self.rho_max).asin() / self.rho_max.asin() * self.n as f64 + Self::EXTRA as f64
    }

    /// $\psi\_\xi(\vert\rho\vert)$.
    #[inline]
    pub fn psi_xi(&self, rho: f64) -> f64 {
        self.psi.eval(self.t(rho))
    }

    /// $\sigma\_v^2(\vert\rho\vert)$.
    #[inline]
    pub fn sigma_v2(&self, rho: f64) -> f64 {
        self.sig.eval(self.t(rho))
    }

    /// The tabulated coherences $\vert\rho\vert\_i$.
    pub fn rho_grid(&self) -> Vec<f64> {
        let phi_max = self.rho_max.asin();
        (0..=self.n).map(|i| (phi_max * i as f64 / self.n as f64).sin()).collect()
    }

    /// The table as the $f\_{32}$ GPU kernel reads it: `(rho_max, scale, extra, data)` with
    /// $t = \arcsin(\min(\vert\rho\vert, \rho\_{max}))\cdot\mathrm{scale} + \mathrm{extra}$ and `data` the
    /// node values and slopes of $\psi\_\xi$ then $\sigma\_v^2$, each `nodes` long, in $f\_{32}$:
    /// `[psi_y, psi_d, sig_y, sig_d]`. `rho_max` and `scale` as (hi, lo) pairs, lo $= 0$ here.
    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_data(&self) -> ([f32; 2], [f32; 2], f32, Vec<f32>) {
        let data = [&self.psi.y, &self.psi.d, &self.sig.y, &self.sig.d].into_iter().flatten().map(|&v| v as f32).collect();
        ([self.rho_max as f32, 0.0], [(self.n as f64 / self.rho_max.asin()) as f32, 0.0], Self::EXTRA as f32, data)
    }

    /// [`gpu_data`](Self::gpu_data) for the df64 kernels: every value as its df64 pair
    /// ([`split`](crate::gpu::df64::split)), `data` interleaved `[hi, lo, hi, lo, ...]`.
    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_data_df64(&self) -> ([f32; 2], [f32; 2], f32, Vec<f32>) {
        use crate::gpu::df64::split;
        let data = [&self.psi.y, &self.psi.d, &self.sig.y, &self.sig.d].into_iter().flatten().flat_map(|&v| split(v)).collect();
        (split(self.rho_max), split(self.n as f64 / self.rho_max.asin()), Self::EXTRA as f32, data)
    }

    /// Grid intervals $n$.
    pub fn intervals(&self) -> usize { self.n }
    pub fn name(&self) -> &str { &self.name }
    pub fn xi(&self) -> f64 { self.xi }
    pub fn normalized(&self) -> bool { self.normalized }
}
