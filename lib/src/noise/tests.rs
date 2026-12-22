//! Tests of the phase-noise models and tables (theory, cross-model agreement, the
//! "Fast noise reduction" paper's KL table).

use super::table::{cdf, central_mass, kl_distance, psi_xi, sigma_v2};
use super::*;
use core::f64::consts::PI;

fn total(m: &dyn PhaseModel, rho: f64) -> f64 {
    central_mass(m, rho, PI)
}

/// Single-look closed form (Lee et al. 1994 / Tough et al.):
/// $f\_1 = \frac{1-\vert\rho\vert^2}{2\pi(1-\beta^2)}\big[1 + \frac{\beta \arccos(-\beta)}{\sqrt{1-\beta^2}}\big]$.
fn single_look(psi: f64, rho: f64) -> f64 {
    let b = rho * psi.cos();
    (1.0 - rho * rho) / (2.0 * PI * (1.0 - b * b)) * (1.0 + b * (-b).acos() / (1.0 - b * b).sqrt())
}

#[test]
fn densities_integrate_to_one() {
    for rho in [0.0, 0.3, 0.7, 0.9, 0.99, 0.995] {
        for l in [1.0, 1.5, 2.0, 3.49, 8.0, 16.0, 100.0, 1000.0] {
            let t = total(&Lee::new(l), rho);
            assert!((t - 1.0).abs() < 1e-9, "Lee L={l} rho={rho}: {t}");
        }
        for l in [2u32, 3, 8, 16, 100] {
            let t = total(&Gierull::new(l), rho);
            assert!((t - 1.0).abs() < 1e-9, "Gierull L={l} rho={rho}: {t}");
        }
    }
}

#[test]
fn uniform_at_zero_coherence_and_even() {
    for psi in [-3.0, -1.0, 0.0, 0.5, 2.9] {
        assert!((Lee::new(7.3).pdf(psi, 0.0) - 0.5 / PI).abs() < 1e-15);
        assert!((Gierull::new(7).pdf(psi, 0.0) - 0.5 / PI).abs() < 1e-14);
        assert!((Lee::new(5.0).pdf(psi, 0.8) - Lee::new(5.0).pdf(-psi, 0.8)).abs() < 1e-15);
    }
}

#[test]
fn single_look_closed_form() {
    for rho in [0.2, 0.7, 0.95] {
        for i in 0..=40 {
            let psi = -PI + 2.0 * PI * i as f64 / 40.0;
            let (a, b) = (Lee::new(1.0).pdf(psi, rho), single_look(psi, rho));
            assert!((a - b).abs() <= 1e-13 * b.max(1e-3), "psi={psi} rho={rho}: {a} vs {b}");
        }
    }
}

/// For integer $L$ the two closed forms are the same function. Gierull's form adds a negative
/// $S\_1 = A\beta(1-\beta^2)^{-L-\frac12}$ to positive terms when $\beta \lt  0$, so its rounding error is
/// of order $\varepsilon(f + \vert S\_1\vert)$; the tolerance is $10^{-12}(f + \vert S\_1\vert)$, i.e. relative
/// $10^{-12}$ wherever there is no cancellation.
#[test]
fn lee_equals_gierull_for_integer_looks() {
    for l in [2u32, 3, 5, 8, 16, 32] {
        let lf = l as f64;
        for rho in [0.1, 0.5, 0.7, 0.9, 0.95] {
            for i in 0..=200 {
                let psi = -PI + 2.0 * PI * i as f64 / 200.0;
                let (a, g) = (Lee::new(lf).pdf(psi, rho), Gierull::new(l).pdf(psi, rho));
                let b = rho * psi.cos();
                let s1 = ((ln_gamma(lf + 0.5) - ln_gamma(lf) + lf * (1.0 - rho * rho).ln() - (2.0 * PI.sqrt()).ln())
                    + b.abs().ln() - (lf + 0.5) * (1.0 - b * b).ln()).exp();
                assert!((a - g).abs() <= 1e-12 * (a + s1), "L={l} rho={rho} psi={psi}: {a} vs {g}");
            }
        }
    }
    assert_eq!(Gierull::nearest(3.49), Gierull::new(3));
    assert_eq!(Gierull::nearest(1.2), Gierull::new(2));
}

/// No overflow / NaN where the R implementation of the Lee pdf fails ($L > 171$), up to
/// $L = 10^4$ and $\vert\rho\vert = 0.999$; the two ${}\_2F\_1$ forms agree across their switch.
#[test]
fn lee_is_stable_for_large_looks_and_coherence() {
    for l in [171.5, 500.0, 1000.0, 10_000.0] {
        for rho in [0.5, 0.99, 0.999] {
            for i in 0..=100 {
                let v = Lee::new(l).pdf(-PI + 2.0 * PI * i as f64 / 100.0, rho);
                assert!(v.is_finite() && v >= 0.0, "L={l} rho={rho}: {v}");
            }
        }
    }
    // the direct and the connection forms are the same function: equal (relative 1e-12) where
    // the direct form does not cancel (beta >= 0), around the switch z = 1/2 and away from it
    for l in [1.0, 2.0, 9.3, 60.0] {
        for b in [0.05, 0.3, 0.6, 0.7, 0.7071, 0.75, 0.9] {
            let (d, c) = (Lee::new(l).pdf_direct(b, 0.95), Lee::new(l).pdf_connection(b, 0.95));
            assert!((d - c).abs() <= 1e-12 * d, "L={l} beta={b}: {d} vs {c}");
        }
    }
}

#[test]
fn table_limits_and_monotonicity() {
    let xi = 0.9;
    // rho = 0: uniform, psi_xi = xi pi, sigma_v^2 = (xi pi)^3 / (3 pi)
    let t = NoiseTable::build_with(&Lee::new(8.0), xi, false, 64);
    assert!((t.psi_xi(0.0) - xi * PI).abs() < 1e-9);
    assert!((t.sigma_v2(0.0) - (xi * PI).powi(3) / (3.0 * PI)).abs() < 1e-9);
    let tn = NoiseTable::build_with(&Lee::new(8.0), xi, true, 64);
    assert!((tn.sigma_v2(0.0) - (xi * PI).powi(3) / (3.0 * PI) / xi).abs() < 1e-9);
    // decreasing in rho
    let g = t.rho_grid();
    for w in g.windows(2) {
        assert!(t.psi_xi(w[1]) < t.psi_xi(w[0]) + 1e-12 && t.sigma_v2(w[1]) < t.sigma_v2(w[0]) + 1e-12);
    }
    // decreasing in L at fixed rho
    let t16 = NoiseTable::build_with(&Lee::new(16.0), xi, false, 64);
    assert!(t16.psi_xi(0.6) < t.psi_xi(0.6));
    // deterministic (parallel build)
    let again = NoiseTable::build_with(&Lee::new(8.0), xi, false, 64);
    assert_eq!(again.psi_xi(0.731), t.psi_xi(0.731));
}

/// Interpolation error inside the intervals (5 points each, [`U`]), against a direct solve: the
/// default $n = 1024$ below $3 \cdot 10^{-10}$ rad for $\psi\_\xi$ and relative $3 \cdot 10^{-10}$ for
/// $\sigma\_v^2$; the $f\_{32}$-GPU size $n = 256$ below $10^{-7}$ / $10^{-7}$.
#[test]
fn table_interpolation_error() {
    for (n, ep, es) in [(NoiseTable::DEFAULT_N, 3e-10, 3e-10), (NoiseTable::GPU_F32_N, 1e-7, 1e-7)] {
        for model in [&Lee::new(4.0) as &dyn PhaseModel, &Lee::new(16.0), &Gierull::new(8)] {
            let t = NoiseTable::build_with(model, 0.9, false, n);
            let g = t.rho_grid();
            for k in (0..g.len() - 1).step_by(7).chain([g.len() - 2]).flat_map(|k| U.map(|u| k as f64 + u)) {
                let rho = (NoiseTable::RHO_MAX.asin() * k / n as f64).sin();
                let p = psi_xi(model, rho, 0.9);
                let s = sigma_v2(model, rho, p, 0.9, false);
                assert!((t.psi_xi(rho) - p).abs() < ep, "{} n={n} rho={rho}: {} vs {p}", model.name(), t.psi_xi(rho));
                assert!((t.sigma_v2(rho) - s).abs() < es * s, "{} n={n} rho={rho}: {} vs {s}", model.name(), t.sigma_v2(rho));
            }
        }
    }
}

/// The table size: explicit, else 256 for the $f\_{32}$ GPU and 1024 otherwise.
#[test]
fn table_size_resolution() {
    let c = NoiseConfig::new(4.0);
    assert_eq!((c.resolved_table_size(false), c.resolved_table_size(true)), (1024, 256));
    let c = c.table_size(4096);
    assert_eq!((c.resolved_table_size(false), c.resolved_table_size(true)), (4096, 4096));
    assert_eq!(NoiseTable::build_with(&Lee::new(4.0), 0.9, false, 300).intervals(), 300);
}

/// Table 2 of the "Fast noise reduction" paper: $d\_{KL}(\text{Lee}\_{L+0.49}, \text{Gierull}\_L)$ at
/// $\vert\rho\vert = 0.7$.
///
/// Checked against an independent arbitrary-precision computation (mpmath `hyp2f1` + `quad`,
/// 40 digits; 160 for $L = 170$) to relative $10^{-4}$. The paper's printed values agree to their
/// last digit except $L = 100$: printed $5.8\cdot10^{-6}$, true $6.003\cdot10^{-6}$ (most likely the
/// numerical trouble of the R `hyp2f1` near $L \approx 171$ that the paper itself reports).
#[test]
fn paper_kl_table() {
    for (l, mpmath, printed) in [
        (3u32, 5.35019e-3, 0.0054), (20, 1.50089e-4, 0.0002), (100, 6.00302e-6, 5.8e-6), (170, 2.0771e-6, 2.1e-6),
    ] {
        let d = kl_distance(&Lee::new(l as f64 + 0.49), &Gierull::new(l), 0.7);
        eprintln!("L = {l}: d_KL = {d:.5e} (mpmath {mpmath:e}, paper {printed:e})");
        assert!((d - mpmath).abs() <= 1e-4 * mpmath, "L={l}: d_KL = {d:e}, mpmath {mpmath:e}");
    }
    // the remaining printed values agree to their last digit
    for (l, printed, half_ulp) in [(10u32, 0.0006, 0.00005), (50, 2.4e-5, 0.05e-5)] {
        let d = kl_distance(&Lee::new(l as f64 + 0.49), &Gierull::new(l), 0.7);
        assert!((d - printed).abs() <= half_ulp, "L={l}: d_KL = {d:e}, paper {printed:e}");
    }
}

/// The cumulative distribution goes from 0 at $-\pi$ to 1 at $\pi$, is non-decreasing and
/// symmetric ($F(-\psi) = 1 - F(\psi)$), and $F(\psi\_\xi) - F(-\psi\_\xi) = \xi$: the dashed lines of the
/// CDF figures.
#[test]
fn cdf_is_a_distribution_function() {
    for model in [&Lee::new(3.49) as &dyn PhaseModel, &Lee::new(16.0), &Gierull::new(8)] {
        for rho in [0.0, 0.5, 0.9] {
            assert!(cdf(model, rho, -PI).abs() < 1e-12 && (cdf(model, rho, PI) - 1.0).abs() < 1e-9);
            let mut prev = 0.0;
            for i in 0..=100 {
                let x = -PI + 2.0 * PI * i as f64 / 100.0;
                let f = cdf(model, rho, x);
                assert!(f >= prev - 1e-14 && (0.0..=1.0).contains(&f), "{} rho={rho} psi={x}: {f}", model.name());
                assert!((cdf(model, rho, -x) - (1.0 - f)).abs() < 1e-12);
                prev = f;
            }
            let p = psi_xi(model, rho, 0.9);
            assert!((cdf(model, rho, p) - cdf(model, rho, -p) - 0.9).abs() < 1e-12);
        }
    }
}


/// Fractions inside an interval where the interpolation error is sampled: the error of
/// second-order slopes peaks near $\frac13$ and $\frac23$ and vanishes at the midpoint.
const U: [f64; 5] = [0.2, 1.0 / 3.0, 0.5, 2.0 / 3.0, 0.8];

/// Interpolation error (max over 5 points per interval, against a direct solve) and build time
/// against the grid size $n$. Prints a table; run with `--ignored --nocapture`.
#[test]
#[ignore]
fn table_error_vs_n() {
    for model in [&Lee::new(1.0) as &dyn PhaseModel, &Lee::new(4.0), &Lee::new(16.0), &Gierull::new(8)] {
        for n in [256usize, 512, 1024, 2048, 4096] {
            let t0 = std::time::Instant::now();
            let t = NoiseTable::build_with(model, 0.9, false, n);
            let build = t0.elapsed();
            let (mut ep, mut es) = (0.0f64, 0.0f64);
            for k in (0..n).flat_map(|k| U.map(|u| k as f64 + u)) {
                let rho = (NoiseTable::RHO_MAX.asin() * k / n as f64).sin();
                let p = psi_xi(model, rho, 0.9);
                let s = sigma_v2(model, rho, p, 0.9, false);
                ep = ep.max((t.psi_xi(rho) - p).abs());
                es = es.max(((t.sigma_v2(rho) - s) / s).abs());
            }
            println!("{:>12} n={n:>5}  psi {ep:.2e} rad  sigma rel {es:.2e}  build {build:.2?}", model.name());
        }
    }
}
