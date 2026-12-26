//! $\psi\_\xi(\vert\rho\vert)$ and $\sigma\_v^2(\vert\rho\vert)$ tables for the sigma range and the MMSE.
//!
//! ![psi_xi for Lee and Gierull](../../../noise_psi_xi.png)
//!
//! $\psi\_\xi(\vert\rho\vert)$ at $\xi = 0.9$ for integer $L$: Lee (lines) and Gierull (dots) give the same
//! table.
//!
//! # Per point (the "direct" functions, also the reference for the tables)
//!
//! * [`psi_xi`]: the pdf is even, so $G(\psi) = 2\int\_0^\psi f$ and $\psi\_\xi$ solves $G(\psi\_\xi) = \xi M$,
//!   $M$ the computed [`total_mass`] ($= 1$ up to rounding). Newton steps ($G^\prime = 2f$) safeguarded by
//!   bisection on the bracket $[0, \pi]$, until a step is below 2 ulp of $\psi$. (The R reference
//!   does a linear search with a fixed step.)
//! * [`sigma_v2`]: $\sigma\_v^2 = 2\int\_0^{\psi\_\xi}\psi^2 f / M$, as printed in Lee 2020 eq. 4; with
//!   `normalized` it is divided by $\xi$, the variance of the truncated distribution.
//!   $\bar\psi\_v = 0$ exactly by symmetry. [`solve`] gives both from one $M$.
//!
//! ## Their accuracy
//!
//! The integrals are adaptive Gauss–Kronrod ([`integrate`], relative
//! tolerance $10^{-12}$, QUADPACK's error estimate, compensated sums), and agree with a uniform
//! 2048-panel rule to $\le 1.6 \cdot 10^{-15}$. What limited the solves was the **pdf's rounding**, which
//! the root amplifies by $\xi / (2 f(\psi\_\xi)\psi\_\xi)$ (up to $\approx 4$): at $L = 128$ the
//! fourth difference of $\psi\_\xi(\rho)$ at step $10^{-5}$, a measure of point-to-point noise
//! (`solve_smoothness`), was $3 \cdot 10^{-13}$, and tightening the quadrature to $10^{-15}$ changed
//! nothing (at 100× the cost). Each fix removed one source (details in [`lee`](super::lee)):
//!
//! | change | $\Delta^4\psi\_\xi / \psi\_\xi$ at $L = 128$ |
//! |---|---|
//! | before | $2 \cdot 10^{-14}$ – $3 \cdot 10^{-13}$ |
//! | roots and moments relative to the computed mass $M$ (cancels every $\psi$-independent factor) | $\le 1.5 \cdot 10^{-13}$ |
//! | $w = (1 - \vert\rho\vert^2)(1 + q)$: the large $L\ln(1 - \vert\rho\vert^2)$ cancels analytically | $\le 7.5 \cdot 10^{-14}$ |
//! | connection form where the direct one adds two large logs | $\le 5.4 \cdot 10^{-14}$ |
//! | $M$ from the even part, without the cancelling tail | (bias $2.4 \cdot 10^{-15}$ remains) |
//! | $\ln(1 - \vert\rho\vert^2)$ from an exact $\vert\rho\vert^2$ | $\le 1.2 \cdot 10^{-14}$ (all $L \le 128$) |
//!
//! $1.2 \cdot 10^{-14}$ in the fourth difference is about $10^{-15}$ of noise: the solves are now
//! accurate to a few ulp. Against 40-digit mpmath (`lee_matches_mpmath`): the pdf to
//! $\le 1.5 \cdot 10^{-15}$ where it matters, $\psi\_\xi$ and $\sigma\_v^2$ to $\le 10^{-14}$; $M = 1$ to 8 ulp
//! (`total_mass_is_one`).
//!
//! # Chebyshev table
//!
//! [`NoiseTable::build`] (the default, [`Interpolation::Chebyshev`]) interpolates in the coherence
//! angle $\varphi = \arcsin\vert\rho\vert \in [0, \arcsin\rho\_{max}]$, $\rho\_{max} = 0.999$, the two smooth $O(1)$ curves
//!
//! $$g = \frac{\psi\_\xi}{\cos\varphi} = \frac{\psi\_\xi}{\sqrt{1 - \vert\rho\vert^2}}, \qquad r = \frac{\sigma\_v^2}{\psi\_\xi^2},$$
//!
//! unnormalised. $\psi\_\xi$ itself falls like $\sqrt{1 - \vert\rho\vert^2}$ near 1 and $\sigma\_v^2$ like its square (to
//! $\approx 10^{-5}$ at $\rho\_{max}$): an absolute error of $10^{-16}$ there would be $10^{-11}$ relative. A
//! lookup takes $\sqrt{(1 - \vert\rho\vert)(1 + \vert\rho\vert)}$ from the **input** $\vert\rho\vert$, so that steep factor
//! carries no interpolation error, and divides by $\xi$ only at lookup if normalised (the same table
//! serves both conventions).
//!
//! The pieces (`Cheb`): $d = 16$ Chebyshev–Lobatto points per interval (the ends shared), the
//! coefficients by a DCT, starting from [`NoiseTable::CHEB_BASE`] $= 4$ equal intervals and halving
//! an interval while the last two coefficients of either curve exceed $2 \cdot 10^{-15}$ of
//! $\sum\vert c\_n\vert$ (their geometric decay estimates the interpolation error), at most 8 times, and only
//! while halving still shrinks that tail (once it is near the rounding noise of the solves it
//! stops shrinking). The breakpoints are dyadic, so a lookup finds its interval through an index of
//! the finest cells: $\varphi \cdot$ cells$/\varphi\_{max}$, one array read, no search. Within it,
//! $u = (\varphi - m\_j) s\_j \in [-1, 1]$ and the two polynomials, stored in the monomial basis of $u$
//! (converted once; their coefficients fall like $4^{-k}$), are evaluated by Estrin's scheme: a tree
//! 5 multiply-adds deep where Clenshaw's recurrence is a chain of 32.
//!
//! Against direct solves on 406 coherences (`cheb_study`, `cheb_accuracy`):
//!
//! | $L$ | intervals | solves | max relative error ($\psi\_\xi$, $\sigma\_v^2$) |
//! |---|---|---|---|
//! | 1 | 7 | ≈ 120 | $4 \cdot 10^{-15}$ |
//! | 3.49, 4 | 9 | ≈ 150 | $4 \cdot 10^{-15}$ |
//! | 16 | 11 | ≈ 190 | $4 \cdot 10^{-15}$ |
//! | 80, 128 | 16 | ≈ 270 | $5 \cdot 10^{-15}$ |
//! | 1000 | 20 | 545 | $7 \cdot 10^{-14}$ |
//!
//! That is the solves' own noise ($\approx 10^{-15}$) times the interpolant's Lebesgue constant, i.e. the
//! table is as accurate as the per-pixel solve. Other degrees reach the same accuracy with more
//! intervals ($d = 12$: 14–47; $d = 8$: 75–264) and cost per lookup roughly in proportion to $d$
//! on Clenshaw, much less on Estrin; $d = 16$ keeps the tables smallest
//! (about 2–5 KB) for the [precomputed](super::precomputed) set. Build: 5–45 ms natively
//! (parallel), 80–200 ms in single-threaded wasm; a lookup costs 20 ns (PCHIP: 18 ns), the whole
//! filter within 1 % on the CPU and 0–3 % on the GPU (`notes/precision.md`).
//!
//! History of the scheme: uniform intervals in $\varphi$ needed hundreds of intervals for large $L$
//! ($5 \cdot 10^{-4}$ at $L = 1000$ with 64), where $\psi\_\xi$ bends sharply around $\vert\rho\vert \approx 1/\sqrt L$;
//! the first adaptive version split to its depth limit chasing the solves' noise until the
//! plateau stop, which itself must only apply near the noise level: an interval not yet resolved
//! can also shrink its tail by less than 4× per halving ($d = 8$, $L = 1000$ came out $10^{-2}$ off).
//!
//! # PCHIP table (deprecated)
//!
//! [`Interpolation::Pchip`], [`NoiseTable::build_with`]: both curves solved directly on the grid
//!
//! $$\vert\rho\vert\_i = \sin\varphi\_i, \qquad \varphi\_i = \frac{i}{n}\arcsin\rho\_{max}, \quad i = 0..n,$$
//!
//! and a monotone cubic Hermite between nodes (fourth-order central slopes + Fritsch–Carlson
//! limiter, see `Pchip::new`), with two extra nodes beyond each end (below 0 at negative $\rho$: the
//! pdf formula is analytic in $\rho$) so the end intervals have two-sided slopes. Kept to reproduce
//! earlier results and for benchmarks; [`NoiseConfig::warnings`](super::NoiseConfig::warnings) flags
//! it. Its error falls as $n^{-4}$. Worst case over 5 points per interval ($u = 0.2, \frac13, \frac12,
//! \frac23, 0.8$), against direct solves, $\xi = 0.9$, the largest over Lee $L \in \\{1, 4, 16\\}$ and
//! Gierull $L = 8$ (`table_error_vs_n`; measured before the solves above were tightened):
//!
//! | $n$ | $\max\vert\Delta\psi\_\xi\vert$ (rad) | $\max\vert\Delta\sigma\_v^2\vert / \sigma\_v^2$ | build (Lee, $L = 16$) |
//! |---|---|---|---|
//! | 256 ($f\_{32}$ GPU) | $5.5 \cdot 10^{-8}$ | $3.7 \cdot 10^{-8}$ | 10 ms |
//! | 512 | $3.3 \cdot 10^{-9}$ | $2.5 \cdot 10^{-9}$ | 19 ms |
//! | **1024** (its default) | $2.1 \cdot 10^{-10}$ | $1.6 \cdot 10^{-10}$ | 38 ms |
//! | 2048 | $1.3 \cdot 10^{-11}$ | $1.0 \cdot 10^{-11}$ | 78 ms |
//! | 4096 | $8.7 \cdot 10^{-13}$ | $2.4 \cdot 10^{-12}$ | 147 ms |
//!
//! [`NoiseTable::DEFAULT_N`] $= 1024$ is its default on the CPU and the GPU in double-$f\_{32}$; the GPU in
//! plain $f\_{32}$ resolves only $\approx 2.4 \cdot 10^{-7}$ rad near $\pi$, so it defaults to
//! [`NoiseTable::GPU_F32_N`] $= 256$ ([`NoiseConfig::resolved_table_size`](super::NoiseConfig::resolved_table_size)).
//! The Chebyshev table needs no such variant: the $f\_{32}$ kernel evaluates the same pieces in $f\_{32}$.
//!
//! History: the first tables had $n = 256$ and second-order slopes $\frac{y\_{i+1} - y\_{i-1}}{2}$, an
//! $O(n^{-3})$ error that vanishes at the interval midpoints, where it was measured
//! ($10^{-6}$ rad there; $\approx 4 \cdot 10^{-6}$ at $u \approx \frac13$ for $L = 16$). A grid
//! $\rho = \rho\_{max}\sin(\frac{\pi}{2}\frac{i}{n})$, flat at its last node, was worse still.

use super::{lee::one_minus_sq, quad::integrate, PhaseModel};
use core::f64::consts::PI;
use rayon::prelude::*;

/// Absolute / relative tolerances of the table integrals.
const EPS_ABS: f64 = 1e-300;
const EPS_REL: f64 = 1e-12;

/// $G(\psi) = 2\int\_0^\psi f$.
pub fn central_mass(model: &dyn PhaseModel, rho: f64, psi: f64) -> f64 {
    central_mass_tol(model, rho, psi, EPS_REL)
}

/// [`central_mass`] to relative tolerance `eps_rel`.
pub(crate) fn central_mass_tol(model: &dyn PhaseModel, rho: f64, psi: f64, eps_rel: f64) -> f64 {
    2.0 * integrate(|x| model.pdf(x, rho), 0.0, psi, EPS_ABS, eps_rel).0
}

/// Cumulative distribution $F(\psi) = \int\_{-\pi}^{\psi} f$, $\psi \in [-\pi, \pi]$: rises from $0$ to
/// $1$. The pdf is even, so $F(\psi) = \frac12 + \frac12\,\mathrm{sign}(\psi)\,G(\vert\psi\vert)$ with the central
/// mass $G$ ([`central_mass`]), and $F(\psi\_\xi) - F(-\psi\_\xi) = G(\psi\_\xi) = \xi$.
pub fn cdf(model: &dyn PhaseModel, rho: f64, psi: f64) -> f64 {
    let psi = psi.clamp(-PI, PI);
    let half = 0.5 * central_mass(model, rho, psi.abs());
    (if psi >= 0.0 { 0.5 + half } else { 0.5 - half }).clamp(0.0, 1.0)
}

/// Total mass $M = G(\pi) = 2\int\_0^\pi f$ as computed, $= 1$ up to rounding.
///
/// The roots and moments are taken **relative to it**, $G(\psi\_\xi) = \xi M$ and
/// $\sigma\_v^2 = 2\int\_0^{\psi\_\xi}\psi^2 f / M$: every pdf here is a $\psi$-independent factor
/// times a shape, e.g. $(1 - \vert\rho\vert^2)^L$ for Lee, formed in log scale
/// ($L\ln(1 - \vert\rho\vert^2) \approx -500$ at $L = 128$, $\vert\rho\vert = 0.99$), so the factor carries a relative error of
/// $\epsilon\vert L\ln(1 - \vert\rho\vert^2)\vert \approx 10^{-13}$, different at each $\rho$. Dividing by $M$
/// cancels it exactly; without it the root inherits it amplified by $\xi/(2 f(\psi\_\xi)\psi\_\xi)$,
/// up to $10^{-12}$ of $\rho$-to-$\rho$ noise at $L = 128$.
///
/// Computed as $4\int\_0^{\pi/2} f\_e$ ([`PhaseModel::pdf_even`]), so the tail $\psi \gt \frac{\pi}{2}$, where the pdf
/// is a cancelling difference (relative error up to $10^{-11}$ at $L = 128$, $\vert\rho\vert = 0.2$), does not enter.
pub fn total_mass(model: &dyn PhaseModel, rho: f64) -> f64 {
    total_mass_tol(model, rho, EPS_REL)
}

/// [`total_mass`] to relative tolerance `eps_rel`.
pub(crate) fn total_mass_tol(model: &dyn PhaseModel, rho: f64, eps_rel: f64) -> f64 {
    4.0 * integrate(|x| model.pdf_even(x, rho), 0.0, 0.5 * PI, EPS_ABS, eps_rel).0
}

/// Phase limit $\psi\_\xi$: $2\int\_0^{\psi\_\xi} f = \xi$, $0 \lt  \xi \le 1$ (relative to the
/// computed [`total_mass`]).
pub fn psi_xi(model: &dyn PhaseModel, rho: f64, xi: f64) -> f64 {
    psi_xi_tol(model, rho, xi, EPS_REL)
}

/// [`psi_xi`] with the integrals to relative tolerance `eps_rel`.
pub(crate) fn psi_xi_tol(model: &dyn PhaseModel, rho: f64, xi: f64, eps_rel: f64) -> f64 {
    psi_xi_mass(model, rho, xi, eps_rel, total_mass_tol(model, rho, eps_rel))
}

/// [`psi_xi`] given the total mass $M$. Newton steps on $G(\psi)/M - \xi$ until a step is below
/// 2 ulp of $\psi$ (or the residual is exactly 0), bisection when a step leaves the bracket.
fn psi_xi_mass(model: &dyn PhaseModel, rho: f64, xi: f64, eps_rel: f64, mass: f64) -> f64 {
    assert!(xi > 0.0 && xi <= 1.0, "xi must be in (0, 1], got {xi}");
    if xi == 1.0 {
        return PI;
    }
    let (mut lo, mut hi) = (0.0, PI);
    let mut x = xi * PI; // exact for rho = 0 (uniform)
    for _ in 0..200 {
        let g = central_mass_tol(model, rho, x, eps_rel) / mass - xi;
        if g == 0.0 {
            return x;
        }
        if g > 0.0 { hi = x } else { lo = x }
        let d = 2.0 * model.pdf(x, rho) / mass;
        let newton = x - g / d;
        if d > 0.0 && newton > lo && newton < hi {
            let step = newton - x;
            x = newton;
            if step.abs() <= 2.0 * f64::EPSILON * x {
                return x;
            }
        } else {
            x = 0.5 * (lo + hi);
        }
        if hi - lo <= 2.0 * f64::EPSILON * hi {
            return x;
        }
    }
    x
}

/// $\sigma\_v^2 = \int\_{-\psi\_\xi}^{\psi\_\xi}\psi^2 f\,d\psi$ (divided by $\xi$ if `normalized`), relative to
/// the computed [`total_mass`].
pub fn sigma_v2(model: &dyn PhaseModel, rho: f64, psi_xi: f64, xi: f64, normalized: bool) -> f64 {
    let m2 = second_moment_tol(model, rho, psi_xi, EPS_REL) / total_mass(model, rho);
    if normalized { m2 / xi } else { m2 }
}

/// $(\psi\_\xi, \sigma\_v^2)$ together ([`psi_xi`], [`sigma_v2`]), sharing one [`total_mass`].
pub fn solve(model: &dyn PhaseModel, rho: f64, xi: f64, normalized: bool) -> (f64, f64) {
    let (p, s) = solve_tol(model, rho, xi, EPS_REL);
    (p, if normalized { s / xi } else { s })
}

/// [`solve`], unnormalized, with the integrals to relative tolerance `eps_rel`.
pub(crate) fn solve_tol(model: &dyn PhaseModel, rho: f64, xi: f64, eps_rel: f64) -> (f64, f64) {
    let mass = total_mass_tol(model, rho, eps_rel);
    let p = psi_xi_mass(model, rho, xi, eps_rel, mass);
    (p, second_moment_tol(model, rho, p, eps_rel) / mass)
}

/// $2\int\_0^{\psi\_\xi}\psi^2 f$ to relative tolerance `eps_rel` (not divided by the mass).
pub(crate) fn second_moment_tol(model: &dyn PhaseModel, rho: f64, psi_xi: f64, eps_rel: f64) -> f64 {
    2.0 * integrate(|x| x * x * model.pdf(x, rho), 0.0, psi_xi, EPS_ABS, eps_rel).0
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

/// Chebyshev–Lobatto points of $[a, b]$, left to right: $\frac{a+b}{2} - \frac{b-a}{2}\cos\frac{\pi k}{d}$, $k = 0..d$.
pub(crate) fn lobatto(a: f64, b: f64, d: usize) -> Vec<f64> {
    (0..=d).map(|k| if k == 0 { a } else if k == d { b } else { 0.5 * (a + b) - 0.5 * (b - a) * (PI * k as f64 / d as f64).cos() }).collect()
}

/// Chebyshev coefficients of the degree-$d$ interpolant through values `v` at [`lobatto`] points
/// (left to right): $c\_n = \frac{2}{d}\sum\_{l=0}^{d}{}^{\prime\prime} f(u\_l) \cos\frac{\pi n l}{d}$,
/// $u\_l = \cos\frac{\pi l}{d}$, end terms of the sum halved, and $c\_0$, $c\_d$ halved.
pub(crate) fn cheb_coefficients(v: &[f64]) -> Vec<f64> {
    let d = v.len() - 1;
    (0..=d)
        .map(|n| {
            // u_l = cos(pi l / d) runs right to left: value index d - l
            let mut s = 0.0;
            for l in 0..=d {
                let w = if l == 0 || l == d { 0.5 } else { 1.0 };
                s += w * v[d - l] * (PI * ((n * l) % (2 * d)) as f64 / d as f64).cos();
            }
            let c = 2.0 * s / d as f64;
            if n == 0 || n == d { 0.5 * c } else { c }
        })
        .collect()
}

/// Monomial coefficients $a\_k$, $\sum\_k a\_k u^k = \sum\_n c\_n T\_n(u)$, of a Chebyshev series on $[-1, 1]$.
/// The $T\_n$ have integer coefficients (exact in $f\_{64}$ up to degree 50), from
/// $T\_{n+1} = 2uT\_n - T\_{n-1}$; the sums are compensated ([`super::quad`]'s Neumaier sum). Well conditioned
/// here: the tables' $c\_n$ fall at least 8× per degree, so the series converges on a Bernstein
/// ellipse that contains the disc of radius 4, and the $a\_k$ fall like $4^{-k}$.
pub(crate) fn cheb_to_monomial(c: &[f64]) -> Vec<f64> {
    let d = c.len() - 1;
    let (mut t0, mut t1) = (vec![0.0; d + 1], vec![0.0; d + 1]);
    t0[0] = 1.0;
    if d >= 1 {
        t1[1] = 1.0;
    }
    // terms[k]: the products c_n T_n[k], summed at the end
    let mut terms: Vec<Vec<f64>> = vec![Vec::new(); d + 1];
    for n in 0..=d {
        let t = if n == 0 { &t0 } else { &t1 };
        for k in 0..=n {
            if t[k] != 0.0 {
                terms[k].push(c[n] * t[k]);
            }
        }
        if n >= 1 && n < d {
            // T_{n+1} = 2 u T_n - T_{n-1}
            let mut t2 = vec![0.0; d + 1];
            for k in 0..=n {
                t2[k + 1] += 2.0 * t1[k];
                t2[k] -= t0[k];
            }
            t0 = std::mem::replace(&mut t1, t2);
        }
    }
    terms.iter().map(|v| super::quad::neumaier(v)).collect()
}

/// $\sum\_{k=0}^{16} a\_k u^k$ by Estrin's scheme: the pairs $a\_{2i} + a\_{2i+1}u$, then $u^2, u^4, u^8, u^{16}$ combine
/// them in a tree, 5 levels deep instead of Horner's 16 dependent steps.
#[inline(always)]
fn estrin16(a: &[f64], u: f64) -> f64 {
    let u2 = u * u;
    let u4 = u2 * u2;
    let u8 = u4 * u4;
    let q = |i: usize| a[i] + a[i + 1] * u;
    let r0 = q(0) + q(2) * u2;
    let r1 = q(4) + q(6) * u2;
    let r2 = q(8) + q(10) * u2;
    let r3 = q(12) + q(14) * u2;
    let s0 = r0 + r1 * u4;
    let s1 = r2 + r3 * u4;
    (s0 + s1 * u8) + a[16] * (u8 * u8)
}

/// $\sum\_k a\_k u^k$ by Horner's rule (any degree).
#[inline]
fn horner(a: &[f64], u: f64) -> f64 {
    a.iter().rev().fold(0.0, |s, &x| s * u + x)
}

/// Adaptive piecewise Chebyshev interpolant of $K$ functions on $[0, x\_{max}]$, one set of intervals
/// for all of them. Built from `base` equal intervals; an interval is halved while, for any of
/// the functions, the last two coefficients of its degree-$d$ interpolant exceed `tol` times
/// $\sum\_n \vert c\_n \vert$ (the coefficients of an analytic function decay geometrically, so their
/// tail estimates the interpolation error), at most `max_depth` times, and only while halving
/// helps: a half whose tail is not below a quarter of its parent's, and already below
/// $10^{-10}$, has reached the rounding noise of the values (halving an analytic function's
/// interval divides the tail by about $2^d$, noise does not shrink), so it is kept. (Without the
/// $10^{-10}$ bound an interval not yet resolved, whose tail can also shrink by less than 4×, was
/// taken for noise: $L = 1000$ with $d = 8$ came out $10^{-2}$ off.) All breakpoints are then
/// multiples of $h\_f = x\_{max} / (\text{base}\cdot 2^{\text{depth}})$, so a lookup finds its interval in
/// $O(1)$ through `cell`, the interval index of each cell of that finest grid.
#[derive(Clone, Debug)]
pub(crate) struct Cheb {
    pub(crate) d: usize,
    pub(crate) k: usize,
    pub(crate) x_max: f64,
    /// Interval of each finest-grid cell.
    pub(crate) cell: Vec<u16>,
    /// Interval ends.
    pub(crate) ends: Vec<(f64, f64)>,
    /// Per interval $(\frac{a + b}{2}, \frac{2}{b - a})$, so a lookup maps $x$ to $u$ without a division.
    pub(crate) map: Vec<(f64, f64)>,
    /// The coefficients in the monomial basis of $u$ ([`cheb_to_monomial`]), same layout as `c`: what a
    /// lookup evaluates.
    pub(crate) p: Vec<f64>,
    /// Coefficients: interval `j`, function `f`, degree `n` at `(j * k + f) * (d + 1) + n`.
    pub(crate) c: Vec<f64>,
}

impl Cheb {
    /// Largest relative tail taken for rounding noise when it stops shrinking.
    const NOISE_TAIL: f64 = 1e-10;

    /// Interpolates `f` ($x \mapsto$ the $K$ values) on $[0, x\_{max}]$; `f` is called in parallel,
    /// once per distinct abscissa.
    pub(crate) fn build<const K: usize>(f: impl Fn(f64) -> [f64; K] + Sync, x_max: f64, d: usize, base: usize, max_depth: u32, tol: f64) -> Self {
        use std::collections::HashMap;
        let mut cache: HashMap<u64, [f64; K]> = HashMap::new();
        let mut pending: Vec<(f64, f64, u32, f64)> =
            (0..base).map(|j| (x_max * j as f64 / base as f64, x_max * (j + 1) as f64 / base as f64, 0, f64::INFINITY)).collect();
        let mut done: Vec<(f64, f64, u32, Vec<f64>)> = Vec::new();
        while !pending.is_empty() {
            let need: Vec<f64> = {
                let mut v: Vec<f64> = pending.iter().flat_map(|&(a, b, _, _)| lobatto(a, b, d)).filter(|x| !cache.contains_key(&x.to_bits())).collect();
                v.sort_by(f64::total_cmp);
                v.dedup();
                v
            };
            let vals: Vec<[f64; K]> = need.par_iter().map(|&x| f(x)).collect();
            cache.extend(need.iter().map(|x| x.to_bits()).zip(vals));
            let mut next = Vec::new();
            for (a, b, lv, parent_tail) in pending {
                let xs = lobatto(a, b, d);
                let mut coef = Vec::with_capacity(K * (d + 1));
                // largest relative tail over the functions
                let mut tail = 0.0f64;
                for q in 0..K {
                    let c = cheb_coefficients(&xs.iter().map(|x| cache[&x.to_bits()][q]).collect::<Vec<_>>());
                    let scale: f64 = c.iter().map(|v| v.abs()).sum();
                    tail = tail.max(c[d].abs().max(c[d - 1].abs()) / scale);
                    coef.extend(c);
                }
                // a plateau (halving no longer shrinks the tail) means rounding noise only once the
                // tail is that small: an unresolved interval can also shrink by less than 4x
                if tail <= tol || lv >= max_depth || (tail > 0.25 * parent_tail && tail < Self::NOISE_TAIL) {
                    done.push((a, b, lv, coef));
                } else {
                    let m = 0.5 * (a + b);
                    next.push((a, m, lv + 1, tail));
                    next.push((m, b, lv + 1, tail));
                }
            }
            pending = next;
        }
        done.sort_by(|p, q| p.0.total_cmp(&q.0));
        let depth = done.iter().map(|p| p.2).max().unwrap_or(0);
        let ends = done.iter().map(|p| (p.0, p.1)).collect();
        Self::from_parts(d, K, x_max, base << depth, ends, done.into_iter().flat_map(|p| p.3).collect())
    }

    /// From its intervals and coefficients, rebuilding the cell index over `fine` cells.
    ///
    /// # Panics
    ///
    /// If the intervals do not tile $[0, x\_{max}]$ on that grid, or the sizes disagree.
    pub(crate) fn from_parts(d: usize, k: usize, x_max: f64, fine: usize, ends: Vec<(f64, f64)>, c: Vec<f64>) -> Self {
        assert!(d >= 1 && k >= 1 && fine >= 1 && !ends.is_empty(), "empty Chebyshev table");
        assert!(ends.len() <= u16::MAX as usize, "too many intervals");
        assert_eq!(c.len(), ends.len() * k * (d + 1), "coefficient count");
        let mut cell = vec![u16::MAX; fine];
        for (j, &(a, b)) in ends.iter().enumerate() {
            let (i0, i1) = ((a / x_max * fine as f64).round() as usize, (b / x_max * fine as f64).round() as usize);
            assert!(i0 < i1 && i1 <= fine, "interval {j} is not on the cell grid");
            cell[i0..i1].iter_mut().for_each(|c| *c = j as u16);
        }
        assert!(cell.iter().all(|&c| c != u16::MAX), "the intervals do not cover [0, x_max]");
        let map = ends.iter().map(|&(a, b)| (0.5 * (a + b), 2.0 / (b - a))).collect();
        let p = c.chunks_exact(d + 1).flat_map(cheb_to_monomial).collect();
        Self { d, k, x_max, cell, ends, map, p, c }
    }

    /// Cells of the finest grid.
    pub(crate) fn fine(&self) -> usize {
        self.cell.len()
    }

    /// Number of intervals.
    pub(crate) fn intervals(&self) -> usize {
        self.ends.len()
    }

    /// Interval of $x$ (clamped to $[0, x\_{max}]$) and its local abscissa $u \in [-1, 1]$.
    #[inline]
    pub(crate) fn locate(&self, x: f64) -> (usize, f64) {
        let n = self.cell.len();
        let i = ((x.max(0.0) / self.x_max * n as f64) as usize).min(n - 1);
        let j = self.cell[i] as usize;
        let (m, s) = self.map[j];
        (j, ((x - m) * s).clamp(-1.0, 1.0))
    }

    /// Functions 0 and 1 of interval `j` at `u`, from the monomial coefficients: Estrin's scheme
    /// for $d = 16$ (the tables' degree), Horner's rule otherwise.
    #[inline]
    pub(crate) fn eval2_at(&self, j: usize, u: f64) -> (f64, f64) {
        let (n, o) = (self.d + 1, j * self.k * (self.d + 1));
        let (a, b) = (&self.p[o..o + n], &self.p[o + n..o + 2 * n]);
        if self.d == 16 { (estrin16(a, u), estrin16(b, u)) } else { (horner(a, u), horner(b, u)) }
    }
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

/// How a [`NoiseTable`] interpolates between its solved points.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Interpolation {
    /// Adaptive piecewise Chebyshev in $\varphi = \arcsin\vert\rho\vert$, of the scaled curves
    /// $g = \psi\_\xi/\cos\varphi$ and $r = \sigma\_v^2/\psi\_\xi^2$ ([Chebyshev table](self#chebyshev-table)):
    /// as accurate as the direct solve ($\lesssim 5 \cdot 10^{-15}$ relative for $L \le 128$). Default.
    #[default]
    Chebyshev,
    /// **Deprecated**: monotone cubic Hermite on $n$ uniform nodes in $\varphi$
    /// ([PCHIP table](self#pchip-table-deprecated)), error $2 \cdot 10^{-10}$ rad at $n = 1024$. Kept to
    /// reproduce earlier results and for benchmarks.
    Pchip,
}

impl Interpolation {
    /// `"chebyshev"` or `"pchip"`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Chebyshev => "chebyshev",
            Self::Pchip => "pchip",
        }
    }

    /// Parses [`name`](Self::name), case-insensitive.
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "chebyshev" | "cheb" => Some(Self::Chebyshev),
            "pchip" => Some(Self::Pchip),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
enum Interp {
    /// $g$ (function 0) and $r$ (function 1) of the [Chebyshev table](self#chebyshev-table),
    /// unnormalised.
    Cheb(Cheb),
    /// $\psi\_\xi$ and $\sigma\_v^2$ (normalised if the table is) on $n$ intervals, plus
    /// [`NoiseTable::EXTRA`] nodes beyond each end.
    Pchip { n: usize, psi: Pchip, sig: Pchip },
}

/// $\psi\_\xi$ and $\sigma\_v^2$ over $\vert\rho\vert$ for one (model, $L$, $\xi$). See the [module docs](self).
#[derive(Clone, Debug)]
pub struct NoiseTable {
    name: String,
    xi: f64,
    normalized: bool,
    rho_max: f64,
    interp: Interp,
}

impl NoiseTable {
    /// Default PCHIP grid intervals $n$ (CPU, GPU in double-$f\_{32}$); see [PCHIP table](self#pchip-table-deprecated).
    pub const DEFAULT_N: usize = 1024;
    /// Default PCHIP grid intervals for the GPU in plain $f\_{32}$, which cannot resolve a finer table.
    pub const GPU_F32_N: usize = 256;
    /// Largest tabulated coherence (lookups are clamped to it).
    pub const RHO_MAX: f64 = 0.999;
    /// Chebyshev degree $d$ per interval.
    pub const CHEB_DEGREE: usize = 16;
    /// Chebyshev starting intervals, uniform in $\varphi$.
    pub const CHEB_BASE: usize = 4;
    /// Most halvings of a starting interval.
    pub const CHEB_DEPTH: u32 = 8;
    /// Split tolerance on the relative coefficient tail.
    pub const CHEB_TOL: f64 = 2e-15;
    /// PCHIP nodes solved beyond each end ($\rho \lt  0$ and $\rho > \rho\_{max}$), only to give the end
    /// intervals two-sided slopes.
    const EXTRA: usize = 2;

    /// Tabulates `model` for proportion `xi` with the default [`Interpolation::Chebyshev`], in
    /// parallel (≈ 500 solves, 5–45 ms).
    pub fn build(model: &dyn PhaseModel, xi: f64, normalized: bool) -> Self {
        let phi_max = Self::RHO_MAX.asin();
        let cheb = Cheb::build(
            |phi: f64| {
                let rho = phi.sin();
                let (p, s) = solve(model, rho, xi, false);
                [p / one_minus_sq(rho).sqrt(), s / (p * p)]
            },
            phi_max,
            Self::CHEB_DEGREE,
            Self::CHEB_BASE,
            Self::CHEB_DEPTH,
            Self::CHEB_TOL,
        );
        Self { name: model.name(), xi, normalized, rho_max: Self::RHO_MAX, interp: Interp::Cheb(cheb) }
    }

    /// The deprecated [`Interpolation::Pchip`] table with `n` grid intervals.
    #[deprecated(note = "PCHIP tables are 10^5 times less accurate than the Chebyshev default (NoiseTable::build); kept for comparisons and benchmarks")]
    pub fn build_with(model: &dyn PhaseModel, xi: f64, normalized: bool, n: usize) -> Self {
        Self::build_pchip(model, xi, normalized, n)
    }

    /// [`build_with`](Self::build_with) without the deprecation, for the crate's own comparisons.
    pub(crate) fn build_pchip(model: &dyn PhaseModel, xi: f64, normalized: bool, n: usize) -> Self {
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
                solve(model, rho, xi, normalized)
            })
            .collect();
        let (psi, sig): (Vec<f64>, Vec<f64>) = pts.into_iter().unzip();
        Self { name: model.name(), xi, normalized, rho_max, interp: Interp::Pchip { n, psi: Pchip::new(psi), sig: Pchip::new(sig) } }
    }

    /// Fractional PCHIP grid index of $\vert\rho\vert$ (clamped to $[0, \rho\_{max}]$).
    #[inline]
    fn t(&self, n: usize, rho: f64) -> f64 {
        rho.abs().min(self.rho_max).asin() / self.rho_max.asin() * n as f64 + Self::EXTRA as f64
    }

    /// $(\psi\_\xi, \sigma\_v^2)$ at $\vert\rho\vert$ (clamped to $[0, \rho\_{max}]$), one interval search for both.
    ///
    /// Chebyshev: $\varphi = \arcsin\vert\rho\vert$, the interval from the cell index, $u$ from its midpoint and
    /// inverse half-width, $g$ and $r$ by Estrin's scheme on the monomial coefficients, then $\psi\_\xi = g\sqrt{(1 - \vert\rho\vert)(1 + \vert\rho\vert)}$ from the input $\vert\rho\vert$ itself, so
    /// the steep $\sqrt{1 - \vert\rho\vert^2}$ factor carries no interpolation error, and
    /// $\sigma\_v^2 = r\\,\psi\_\xi^2$ (divided by $\xi$ if normalised).
    #[inline]
    pub fn stats(&self, rho: f64) -> (f64, f64) {
        match &self.interp {
            Interp::Cheb(c) => {
                let r = rho.abs().min(self.rho_max);
                let (j, u) = c.locate(r.asin());
                let (g, rr) = c.eval2_at(j, u);
                let p = g * one_minus_sq(r).sqrt();
                let s = rr * p * p;
                (p, if self.normalized { s / self.xi } else { s })
            }
            Interp::Pchip { n, psi, sig } => {
                let t = self.t(*n, rho);
                (psi.eval(t), sig.eval(t))
            }
        }
    }

    /// $\psi\_\xi(\vert\rho\vert)$ (the first of [`stats`](Self::stats), bit for bit).
    #[inline]
    pub fn psi_xi(&self, rho: f64) -> f64 {
        match &self.interp {
            Interp::Cheb(_) => self.stats(rho).0,
            Interp::Pchip { n, psi, .. } => psi.eval(self.t(*n, rho)),
        }
    }

    /// $\sigma\_v^2(\vert\rho\vert)$.
    #[inline]
    pub fn sigma_v2(&self, rho: f64) -> f64 {
        self.stats(rho).1
    }

    /// The interpolation scheme.
    pub fn interpolation(&self) -> Interpolation {
        match self.interp {
            Interp::Cheb(_) => Interpolation::Chebyshev,
            Interp::Pchip { .. } => Interpolation::Pchip,
        }
    }

    /// The coherences where the table changes piece: the PCHIP nodes $\vert\rho\vert\_i$, or the
    /// Chebyshev interval ends $\sin a\_j$ (and $\rho\_{max}$).
    pub fn rho_grid(&self) -> Vec<f64> {
        match &self.interp {
            Interp::Cheb(c) => c.ends.iter().map(|e| e.0.sin()).chain([self.rho_max]).collect(),
            Interp::Pchip { n, .. } => {
                let phi_max = self.rho_max.asin();
                (0..=*n).map(|i| (phi_max * i as f64 / *n as f64).sin()).collect()
            }
        }
    }

    /// The Chebyshev pieces, for the GPU upload.
    #[cfg(feature = "gpu")]
    pub(crate) fn cheb(&self) -> Option<&Cheb> {
        match &self.interp {
            Interp::Cheb(c) => Some(c),
            Interp::Pchip { .. } => None,
        }
    }

    /// The PCHIP table as the $f\_{32}$ GPU kernel reads it: `(rho_max, scale, extra, data)` with
    /// $t = \arcsin(\min(\vert\rho\vert, \rho\_{max}))\cdot\mathrm{scale} + \mathrm{extra}$ and `data` the
    /// node values and slopes of $\psi\_\xi$ then $\sigma\_v^2$, each `nodes` long, in $f\_{32}$:
    /// `[psi_y, psi_d, sig_y, sig_d]`. `rho_max` and `scale` as (hi, lo) pairs, lo $= 0$ here.
    /// `None` for a Chebyshev table.
    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_data(&self) -> Option<([f32; 2], [f32; 2], f32, Vec<f32>)> {
        let Interp::Pchip { n, psi, sig } = &self.interp else { return None };
        let data = [&psi.y, &psi.d, &sig.y, &sig.d].into_iter().flatten().map(|&v| v as f32).collect();
        Some(([self.rho_max as f32, 0.0], [(*n as f64 / self.rho_max.asin()) as f32, 0.0], Self::EXTRA as f32, data))
    }

    /// [`gpu_data`](Self::gpu_data) for the df64 kernels: every value as its df64 pair
    /// ([`split`](crate::gpu::df64::split)), `data` interleaved `[hi, lo, hi, lo, ...]`.
    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_data_df64(&self) -> Option<([f32; 2], [f32; 2], f32, Vec<f32>)> {
        use crate::gpu::df64::split;
        let Interp::Pchip { n, psi, sig } = &self.interp else { return None };
        let data = [&psi.y, &psi.d, &sig.y, &sig.d].into_iter().flatten().flat_map(|&v| split(v)).collect();
        Some((split(self.rho_max), split(*n as f64 / self.rho_max.asin()), Self::EXTRA as f32, data))
    }

    /// Pieces: PCHIP grid intervals $n$, or Chebyshev intervals.
    pub fn intervals(&self) -> usize {
        match &self.interp {
            Interp::Cheb(c) => c.intervals(),
            Interp::Pchip { n, .. } => *n,
        }
    }
    pub fn name(&self) -> &str { &self.name }
    /// Largest tabulated coherence $\rho\_{max}$.
    pub fn rho_max(&self) -> f64 { self.rho_max }
    pub fn xi(&self) -> f64 { self.xi }
    pub fn normalized(&self) -> bool { self.normalized }

    /// The same table with `normalized` set: a Chebyshev table stores unnormalised values and
    /// divides by $\xi$ at lookup, so this is free. `None` for PCHIP, whose nodes are stored as built.
    pub fn with_normalized(mut self, normalized: bool) -> Option<Self> {
        match self.interp {
            Interp::Cheb(_) => {
                self.normalized = normalized;
                Some(self)
            }
            Interp::Pchip { .. } => None,
        }
    }

    /// Format tag and version of [`to_bytes`](Self::to_bytes).
    const MAGIC: &'static [u8; 4] = b"NTC1";

    /// A Chebyshev table as bytes (little-endian): `NTC1`, then `u32` degree $d$, functions $K$,
    /// finest cells, intervals $m$, name length; `f64` $x\_{max}$, $\rho\_{max}$, $\xi$; the name (UTF-8);
    /// $m$ interval ends $(a, b)$ as `f64`; the $m K (d + 1)$ coefficients as `f64`. The values are
    /// unnormalised (`normalized` is not stored). `None` for PCHIP.
    pub fn to_bytes(&self) -> Option<Vec<u8>> {
        let Interp::Cheb(c) = &self.interp else { return None };
        let mut v = Vec::with_capacity(64 + self.name.len() + 8 * (2 * c.ends.len() + c.c.len()));
        v.extend_from_slice(Self::MAGIC);
        for x in [c.d, c.k, c.fine(), c.ends.len(), self.name.len()] {
            v.extend_from_slice(&(x as u32).to_le_bytes());
        }
        for x in [c.x_max, self.rho_max, self.xi] {
            v.extend_from_slice(&x.to_le_bytes());
        }
        v.extend_from_slice(self.name.as_bytes());
        for &(a, b) in &c.ends {
            v.extend_from_slice(&a.to_le_bytes());
            v.extend_from_slice(&b.to_le_bytes());
        }
        for x in &c.c {
            v.extend_from_slice(&x.to_le_bytes());
        }
        Some(v)
    }

    /// Reads [`to_bytes`](Self::to_bytes); returns the table and the bytes consumed.
    pub fn from_bytes(b: &[u8], normalized: bool) -> Result<(Self, usize), String> {
        let mut at = 0usize;
        let mut take = |n: usize| -> Result<&[u8], String> {
            let s = b.get(at..at + n).ok_or_else(|| format!("noise table truncated at byte {at}"))?;
            at += n;
            Ok(s)
        };
        if take(4)? != Self::MAGIC {
            return Err("not a noise table (bad magic)".into());
        }
        let mut u = [0usize; 5];
        for x in &mut u {
            *x = u32::from_le_bytes(take(4)?.try_into().unwrap()) as usize;
        }
        let [d, k, fine, m, name_len] = u;
        let mut f = [0.0f64; 3];
        for x in &mut f {
            *x = f64::from_le_bytes(take(8)?.try_into().unwrap());
        }
        let [x_max, rho_max, xi] = f;
        let name = String::from_utf8(take(name_len)?.to_vec()).map_err(|e| e.to_string())?;
        let mut rd = |n: usize| -> Result<Vec<f64>, String> { Ok(take(8 * n)?.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()) };
        let ends: Vec<(f64, f64)> = rd(2 * m)?.chunks_exact(2).map(|p| (p[0], p[1])).collect();
        let c = rd(m * k * (d + 1))?;
        if k != 2 || !(xi > 0.0 && xi <= 1.0) || !(rho_max > 0.0 && rho_max < 1.0) {
            return Err("noise table header out of range".into());
        }
        let cheb = std::panic::catch_unwind(|| Cheb::from_parts(d, k, x_max, fine, ends, c)).map_err(|_| "inconsistent noise table".to_string())?;
        Ok((Self { name, xi, normalized, rho_max, interp: Interp::Cheb(cheb) }, at))
    }
}
