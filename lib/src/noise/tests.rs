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
    let t = NoiseTable::build_pchip(&Lee::new(8.0), xi, false, 64);
    assert!((t.psi_xi(0.0) - xi * PI).abs() < 1e-9);
    assert!((t.sigma_v2(0.0) - (xi * PI).powi(3) / (3.0 * PI)).abs() < 1e-9);
    let tn = NoiseTable::build_pchip(&Lee::new(8.0), xi, true, 64);
    assert!((tn.sigma_v2(0.0) - (xi * PI).powi(3) / (3.0 * PI) / xi).abs() < 1e-9);
    // decreasing in rho
    let g = t.rho_grid();
    for w in g.windows(2) {
        assert!(t.psi_xi(w[1]) < t.psi_xi(w[0]) + 1e-12 && t.sigma_v2(w[1]) < t.sigma_v2(w[0]) + 1e-12);
    }
    // decreasing in L at fixed rho
    let t16 = NoiseTable::build_pchip(&Lee::new(16.0), xi, false, 64);
    assert!(t16.psi_xi(0.6) < t.psi_xi(0.6));
    // deterministic (parallel build)
    let again = NoiseTable::build_pchip(&Lee::new(8.0), xi, false, 64);
    assert_eq!(again.psi_xi(0.731), t.psi_xi(0.731));
}

/// Interpolation error inside the intervals (5 points each, [`U`]), against a direct solve: the
/// default $n = 1024$ below $3 \cdot 10^{-10}$ rad for $\psi\_\xi$ and relative $3 \cdot 10^{-10}$ for
/// $\sigma\_v^2$; the $f\_{32}$-GPU size $n = 256$ below $10^{-7}$ / $10^{-7}$.
#[test]
fn table_interpolation_error() {
    for (n, ep, es) in [(NoiseTable::DEFAULT_N, 3e-10, 3e-10), (NoiseTable::GPU_F32_N, 1e-7, 1e-7)] {
        for model in [&Lee::new(4.0) as &dyn PhaseModel, &Lee::new(16.0), &Gierull::new(8)] {
            let t = NoiseTable::build_pchip(model, 0.9, false, n);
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
    assert_eq!(NoiseTable::build_pchip(&Lee::new(4.0), 0.9, false, 300).intervals(), 300);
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
            let t = NoiseTable::build_pchip(model, 0.9, false, n);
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

/// Convergence of the direct solves in the quadrature tolerance, against an independent
/// reference: the root of the fixed composite rule (4096 equal $K\_{15}$ panels, compensated sum)
/// by bisection to 1 ulp (`cargo test --release -p insar-phase-filter tolerance_study -- --ignored
/// --nocapture`).
#[test]
#[ignore]
fn tolerance_study() {
    use super::quad::integrate_uniform;
    use super::table::{psi_xi_tol, second_moment_tol};
    use std::time::Instant;
    let reference = |m: &Lee, rho: f64| {
        let g = |x: f64| 2.0 * integrate_uniform(|t| m.pdf(t, rho), 0.0, x, 4096);
        let (mut lo, mut hi) = (0.0f64, PI);
        while hi - lo > 2.0 * f64::EPSILON * hi {
            let mid = 0.5 * (lo + hi);
            if g(mid) < 0.9 { lo = mid } else { hi = mid }
        }
        let p = 0.5 * (lo + hi);
        (p, 2.0 * integrate_uniform(|t| t * t * m.pdf(t, rho), 0.0, p, 4096))
    };
    for l in [1.0, 4.0, 16.0, 128.0] {
        let m = Lee::new(l);
        for rho in [0.0, 0.3, 0.7, 0.95, 0.99, 0.995, 0.997, 0.998, 0.9985, 0.999] {
            let best = if rho == 0.0 { (0.9 * PI, (0.9 * PI).powi(3) / (3.0 * PI)) } else { reference(&m, rho) };
            let mut line = format!("L={l:>5} rho={rho:<6}");
            for eps in [1e-12, 1e-13] {
                let t = Instant::now();
                let p = psi_xi_tol(&m, rho, 0.9, eps);
                let s = second_moment_tol(&m, rho, p, eps);
                let us = t.elapsed().as_secs_f64() * 1e6;
                line += &format!("  {eps:.0e}: {:.1e} {:.1e} {us:5.0}us", ((p - best.0) / best.0).abs(), ((s - best.1) / best.1).abs());
            }
            println!("{line}");
        }
    }
}

/// Error of the adaptive Chebyshev table against direct solves, per degree $d$ and split
/// tolerance, for the scaled functions $g = \psi\_\xi / \sqrt{1 - \rho^2}$, $r = \sigma\_v^2 / \psi\_\xi^2$, at
/// test coherences taken as a lookup takes them (`cargo test --release -p insar-phase-filter
/// cheb_study -- --ignored --nocapture`).
#[test]
#[ignore]
fn cheb_study() {
    use super::lee::one_minus_sq;
    use super::table::Cheb;
    use rayon::prelude::*;
    use std::time::Instant;
    let phi_max = NoiseTable::RHO_MAX.asin();
    let solve = |m: &dyn PhaseModel, rho: f64| super::table::solve(m, rho, 0.9, false);
    let models: Vec<Box<dyn PhaseModel + Sync>> = vec![
        Box::new(Lee::new(1.0)),
        Box::new(Lee::new(4.0)),
        Box::new(Lee::new(16.0)),
        Box::new(Lee::new(80.0)),
        Box::new(Lee::new(128.0)),
        Box::new(Lee::new(1000.0)),
        Box::new(Lee::new(3.49)),
    ];
    let rhos: Vec<f64> = (0..800).map(|k| ((k as f64 * 0.6180339887498949) % 1.0 * phi_max).sin()).chain([0.0, 1e-3, 0.5, 0.99, 0.998, NoiseTable::RHO_MAX]).collect();
    let refs: Vec<Vec<(f64, f64)>> = models.iter().map(|m| rhos.par_iter().map(|&r| solve(&**m, r)).collect()).collect();
    println!("{:>3} {:>7} {:>10} {:>10} {:>9} {:>7} {:>9}", "d", "tol", "max dpsi", "max dsig", "intervals", "solves", "build ms");
    for (d, base) in [(8, 4), (10, 4), (12, 4), (14, 4), (16, 4)] {
        for tol in [2e-15] {
            let (mut ep, mut es, mut ms, mut iv, mut sv) = (0.0f64, 0.0f64, 0.0f64, 0usize, 0usize);
            let mut per = String::new();
            for (m, r) in models.iter().zip(&refs) {
                let t = Instant::now();
                let calls = std::sync::atomic::AtomicUsize::new(0);
                let cheb = Cheb::build(
                    |phi: f64| {
                        calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let rho = phi.sin();
                        let (p, s) = solve(&**m, rho);
                        [p / one_minus_sq(rho).sqrt(), s / (p * p)]
                    },
                    phi_max,
                    d,
                    base,
                    10,
                    tol,
                );
                ms = ms.max(t.elapsed().as_secs_f64() * 1e3);
                iv = iv.max(cheb.intervals());
                sv = sv.max(calls.into_inner());
                let mut e1 = 0.0f64;
                for (&rho, &(p, s)) in rhos.iter().zip(r) {
                    let (j, u) = cheb.locate(rho.asin());
                    let (g, rr) = cheb.eval2_at(j, u);
                    let pp = g * one_minus_sq(rho).sqrt();
                    let ss = rr * pp * pp;
                    let (a, b) = (((pp - p) / p).abs(), ((ss - s) / s).abs());
                    ep = ep.max(a);
                    es = es.max(b);
                    e1 = e1.max(a.max(b));
                }
                per += &format!(" L{}:{e1:.0e}/{}", m.looks(), cheb.intervals());
            }
            println!("{d:>3}/{base:<2} {tol:>7.0e} {ep:>10.1e} {es:>10.1e} {iv:>9} {sv:>7} {ms:>9.1}{per}");
        }
    }
}

/// Point-to-point noise of the direct solves: the fourth difference of $\psi\_\xi(\rho)$ at step
/// $10^{-5}$ (the smooth part is $\approx 10^{-20}$; noise is amplified about 8×), for the adaptive solve
/// and an independent one (uniform 2048-panel $K\_{15}$, bisection), with the uniform mass.
/// $\le 1.2 \cdot 10^{-14}$ for $L \le 128$, i.e. $\approx 10^{-15}$ of noise (`--ignored --nocapture`).
#[test]
#[ignore]
fn solve_smoothness() {
    use super::quad::integrate_uniform;
    use rayon::prelude::*;
    let d4 = |g: &[f64]| g.windows(5).map(|w| (w[0] - 4.0 * w[1] + 6.0 * w[2] - 4.0 * w[3] + w[4]) / g[0]).fold(0.0f64, |a, b| a.max(b.abs()));
    for (l, rho0) in [(128.0, 0.2), (128.0, 0.5), (16.0, 0.2)] {
        let m = Lee::new(l);
        let r: Vec<(f64, f64, f64)> = (0..24)
            .into_par_iter()
            .map(|k| {
                let rho = rho0 + 1e-5 * k as f64;
                let mass = 4.0 * integrate_uniform(|t| m.pdf_even(t, rho), 0.0, 0.5 * PI, 2048);
                let g = |x: f64| 2.0 * integrate_uniform(|t| m.pdf(t, rho), 0.0, x, 2048) / mass;
                let (mut lo, mut hi) = (0.0f64, PI);
                while hi - lo > 2.0 * f64::EPSILON * hi {
                    let mid = 0.5 * (lo + hi);
                    if g(mid) < 0.9 { lo = mid } else { hi = mid }
                }
                (mass, 0.5 * (lo + hi), super::table::psi_xi(&m, rho, 0.9))
            })
            .collect();
        let a: Vec<f64> = r.iter().map(|x| x.0).collect();
        let b: Vec<f64> = r.iter().map(|x| x.1).collect();
        let c: Vec<f64> = r.iter().map(|x| x.2).collect();
        let dmax = r.iter().map(|x| ((x.1 - x.2) / x.1).abs()).fold(0.0f64, f64::max);
        println!("L={l} rho={rho0}: uniform mass-1 {:.1e} d4(mass) {:.1e} d4(psi uniform) {:.1e} d4(psi adaptive) {:.1e} max |adaptive-uniform| {dmax:.1e}", a[0] - 1.0, d4(&a), d4(&b), d4(&c));
    }
}

#[test]
fn ln_one_minus_sq_accuracy() {
    use super::lee::{ln_one_minus_sq, two_square};
    // exact square
    let (h, l) = two_square(0.1);
    assert_eq!(h, 0.1 * 0.1);
    assert!(l != 0.0 && l.abs() < f64::EPSILON * h);
    // ln(1 - x^2) against series / known values
    for &(x, want) in &[(0.0, 0.0), (1e-9, -1e-18), (0.5, -0.2876820724517809), (0.2, -0.040821994520255134)] {
        let got = ln_one_minus_sq(x);
        assert!(got == want || ((got - want) / want).abs() < 4.0 * f64::EPSILON, "x={x}: {got} vs {want}");
    }
}

/// Coherences for the Chebyshev checks: quasi-random in $\varphi$ plus the ends and points near 1.
fn cheb_rhos() -> Vec<f64> {
    let phi_max = NoiseTable::RHO_MAX.asin();
    (0..400).map(|k| ((k as f64 * 0.6180339887498949) % 1.0 * phi_max).sin()).chain([0.0, 1e-3, 0.5, 0.99, 0.998, NoiseTable::RHO_MAX]).collect()
}

/// The default (Chebyshev) table equals the direct solve to its rounding level: relative
/// $\le 2 \cdot 10^{-14}$ on both curves (measured $\lesssim 5 \cdot 10^{-15}$ for Lee, `cheb_study`), and past
/// $\rho\_{max}$ it is clamped.
#[test]
fn cheb_accuracy() {
    use rayon::prelude::*;
    for model in [&Lee::new(1.0) as &dyn PhaseModel, &Lee::new(3.49), &Lee::new(16.0), &Lee::new(128.0), &Gierull::new(8)] {
        let t = NoiseTable::build(model, 0.9, false);
        assert_eq!(t.interpolation(), Interpolation::Chebyshev);
        let worst = cheb_rhos()
            .par_iter()
            .map(|&rho| {
                let (p, s) = super::table::solve(model, rho, 0.9, false);
                let (a, b) = t.stats(rho);
                assert_eq!((a, b), (t.psi_xi(rho), t.sigma_v2(rho)));
                ((a - p) / p).abs().max(((b - s) / s).abs())
            })
            .reduce(|| 0.0, f64::max);
        assert!(worst <= 2e-14, "{}: {worst:e}", model.name());
        assert_eq!(t.stats(1.0), t.stats(NoiseTable::RHO_MAX));
        assert_eq!(t.stats(-0.5), t.stats(0.5));
    }
}

/// Limits, monotonicity on a dense grid (to a few ulp: the curves fall), determinism, and
/// normalisation at lookup.
#[test]
fn cheb_limits_and_monotone() {
    let xi = 0.9;
    let t = NoiseTable::build(&Lee::new(8.0), xi, false);
    // rho = 0: uniform, psi_xi = xi pi, sigma_v^2 = (xi pi)^3 / (3 pi)
    assert!((t.psi_xi(0.0) / (xi * PI) - 1.0).abs() < 1e-14);
    assert!((t.sigma_v2(0.0) / ((xi * PI).powi(3) / (3.0 * PI)) - 1.0).abs() < 1e-14);
    let mut prev = t.stats(0.0);
    for k in 1..=20000 {
        let rho = k as f64 / 20000.0 * NoiseTable::RHO_MAX;
        let s = t.stats(rho);
        assert!(s.0 <= prev.0 * (1.0 + 8.0 * f64::EPSILON) && s.1 <= prev.1 * (1.0 + 8.0 * f64::EPSILON), "rho={rho}: {s:?} after {prev:?}");
        prev = s;
    }
    let again = NoiseTable::build(&Lee::new(8.0), xi, false);
    assert_eq!(again.to_bytes(), t.to_bytes());
    let n = NoiseTable::build(&Lee::new(8.0), xi, true);
    assert!(n.normalized());
    assert_eq!(n.stats(0.42).1, t.stats(0.42).1 / xi);
    assert_eq!(t.clone().with_normalized(true).unwrap().stats(0.42), n.stats(0.42));
    assert!(NoiseTable::build_pchip(&Lee::new(8.0), xi, false, 16).with_normalized(true).is_none());
}

/// `to_bytes` / `from_bytes` round trip exactly, and malformed input is an error, not a panic.
#[test]
fn cheb_bytes_roundtrip() {
    let t = NoiseTable::build(&Lee::new(5.5), 0.8, false);
    let b = t.to_bytes().unwrap();
    let (u, used) = NoiseTable::from_bytes(&b, true).unwrap();
    assert_eq!(used, b.len());
    assert_eq!((u.name(), u.xi(), u.intervals(), u.normalized()), (t.name(), 0.8, t.intervals(), true));
    for rho in [0.0, 0.3, 0.77, 0.999] {
        assert_eq!(u.stats(rho).0, t.stats(rho).0);
        assert_eq!(u.stats(rho).1, t.stats(rho).1 / 0.8);
    }
    assert!(NoiseTable::from_bytes(&b[..b.len() - 1], false).is_err());
    assert!(NoiseTable::from_bytes(b"NOPE", false).is_err());
    let mut bad = b.clone();
    bad[8] = 0x7f; // functions K
    assert!(NoiseTable::from_bytes(&bad, false).is_err());
    assert!(NoiseTable::build_pchip(&Lee::new(2.0), 0.9, false, 8).to_bytes().is_none());
}

/// The embedded tables are those the current code builds (rerun the `noise_tables` example with
/// `--write` when this fails), and `NoiseConfig` uses them.
#[test]
fn precomputed_matches_runtime() {
    use super::precomputed;
    if precomputed::data().is_empty() {
        eprintln!("precomputed-tables feature off: skipped");
        return;
    }
    assert_eq!(precomputed::parse_index(precomputed::data()).unwrap().len(), precomputed::LOOKS.len());
    for l in [1.0, 16.0, 128.0] {
        let e = precomputed::lee(l, 0.9, false).unwrap();
        let f = NoiseTable::build(&Lee::new(l), 0.9, false);
        assert_eq!(e.intervals(), f.intervals());
        for rho in cheb_rhos() {
            let (a, b) = (e.stats(rho), f.stats(rho));
            assert!(((a.0 - b.0) / b.0).abs() <= 1e-14 && ((a.1 - b.1) / b.1).abs() <= 1e-14, "L={l} rho={rho}: {a:?} vs {b:?}");
        }
        // NoiseConfig reads it (and applies normalisation at lookup)
        let c = NoiseConfig::new(l).normalized(true).build();
        assert_eq!(c.stats(0.6), precomputed::lee(l, 0.9, true).unwrap().stats(0.6));
    }
    assert!(precomputed::lee(4.5, 0.9, false).is_none() && precomputed::lee(4.0, 0.8, false).is_none());
}

/// PCHIP still works (old bounds in `table_interpolation_error`) but warns; a table size with
/// Chebyshev is reported as ignored.
#[test]
fn pchip_is_deprecated() {
    let c = NoiseConfig::new(4.0).interpolation(Interpolation::Pchip);
    assert!(c.warnings().iter().any(|w| w.contains("deprecated")), "{:?}", c.warnings());
    let s = c.build();
    assert!((s.psi_xi(0.5) - NoiseConfig::new(4.0).build().psi_xi(0.5)).abs() < 3e-10);
    assert!(NoiseConfig::new(4.0).table_size(512).warnings().iter().any(|w| w.contains("ignored")));
    assert!(NoiseConfig::new(4.0).interpolation(Interpolation::Pchip).table_size(512).warnings().iter().all(|w| !w.contains("ignored")));
    assert!(NoiseConfig::new(4.0).warnings().is_empty());
    assert_eq!(Interpolation::parse("PCHIP"), Some(Interpolation::Pchip));
    assert_eq!(Interpolation::parse(Interpolation::Chebyshev.name()), Some(Interpolation::Chebyshev));
}

/// Lookup time of the Chebyshev table against its degree $d$ (same steps as
/// [`NoiseTable::stats`]), and of PCHIP, $L = 4$ (`--ignored --nocapture`).
#[test]
#[ignore]
fn cheb_lookup_speed() {
    use super::lee::one_minus_sq;
    use super::table::Cheb;
    use std::hint::black_box;
    use std::time::Instant;
    let m = Lee::new(4.0);
    let phi_max = NoiseTable::RHO_MAX.asin();
    let rho: Vec<f64> = (0..1_000_000u64).map(|k| (k.wrapping_mul(2654435761) % 1_000_003) as f64 / 1_000_003.0 * NoiseTable::RHO_MAX).collect();
    let time = |f: &dyn Fn(f64) -> (f64, f64)| {
        (0..7)
            .map(|_| {
                let t = Instant::now();
                let mut s = 0.0;
                for &r in &rho {
                    let (a, b) = f(black_box(r));
                    s += a + b;
                }
                black_box(s);
                t.elapsed().as_secs_f64() * 1e9 / rho.len() as f64
            })
            .fold(f64::INFINITY, f64::min)
    };
    let asin_only = time(&|r: f64| (r.asin(), 0.0));
    println!("asin alone: {asin_only:.1} ns");
    for d in [8usize, 10, 12, 14, 16] {
        let c = Cheb::build(
            |phi: f64| {
                let rho = phi.sin();
                let (p, s) = super::table::solve(&m, rho, 0.9, false);
                [p / one_minus_sq(rho).sqrt(), s / (p * p)]
            },
            phi_max,
            d,
            4,
            10,
            2e-15,
        );
        let ns = time(&|r: f64| {
            let (j, u) = c.locate(r.asin());
            let (g, rr) = c.eval2_at(j, u);
            let p = g * one_minus_sq(r).sqrt();
            (p, rr * p * p)
        });
        println!("d = {d:>2}: {ns:.1} ns per lookup ({} intervals)", c.intervals());
    }
    let p = NoiseTable::build_pchip(&m, 0.9, false, 1024);
    println!("pchip 1024: {:.1} ns", time(&|r: f64| p.stats(r)));
}

/// The Lee pdf, the gamma ratio and the solves against 40-digit mpmath references
/// (`hyp2f1`, `loggamma`, `quad` + `findroot`): a few ulp where the pdf matters, including
/// $L = 128$ at high coherence, where the log-scale terms are large.
#[test]
fn lee_matches_mpmath() {
    // (L, |rho|, psi, mpmath pdf); the last two are in the tail beta < 0 / far from the peak
    let core = [
        (1.0, 0.5, 0.3, 0.3286091865656518368),
        (4.0, 0.9, 0.1, 1.8633397602616870611),
        (16.0, 0.2, 0.4, 0.4073480736802527172),
        (16.0, 0.99, 0.02, 11.387659710839550906),
        (128.0, 0.2, 0.05, 1.2828380643497853324),
        (128.0, 0.5, 0.2, 0.67276916628659211814),
        (128.0, 0.7, 0.01, 6.1735614202731553009),
        (128.0, 0.9, 0.05, 3.3711851433546569625),
        (128.0, 0.99, 0.01, 23.802409619062463774),
        (3.49, 0.7, 1.0, 0.073526063983125064796),
        (128.0, 0.2, 1.5, 0.0011497235073139972003),
    ];
    for (l, rho, psi, want) in core {
        let got = Lee::new(l).pdf(psi, rho);
        assert!(((got - want) / want).abs() < 1e-14, "L={l} rho={rho} psi={psi}: {got:e} vs {want:e}");
    }
    // beta < 0 tail: the direct form cancels there (see the module docs of `lee`)
    let tail = Lee::new(16.0).pdf(2.5, 0.5);
    assert!(((tail - 0.00021793268742439290742) / 0.00021793268742439290742).abs() < 1e-12);
    for (x, want) in [(0.3, -0.94373831641823796107), (3.49, 0.58925392515841815407), (128.0, 2.425038571943289976)] {
        let got = super::ln_gamma_half_ratio(x);
        assert!(((got - want) / want).abs() < 4.0 * f64::EPSILON, "x={x}: {got} vs {want}");
    }
    for (l, rho, p, s) in [(1.0, 0.3, 2.6279114652328524362, 1.5462306360999430992), (4.0, 0.9, 0.32403852764661205706, 0.01951936627063290409), (128.0, 0.5, 0.17967247216520171385, 0.0066370619773551044783)] {
        let (gp, gs) = super::table::solve(&Lee::new(l), rho, 0.9, false);
        assert!(((gp - p) / p).abs() < 1e-14 && ((gs - s) / s).abs() < 1e-14, "L={l} rho={rho}: ({gp}, {gs}) vs ({p}, {s})");
    }
}

/// The total mass $4\int\_0^{\pi/2} f\_e$ is 1 to a few ulp, for small and large $L$ and coherence.
#[test]
fn total_mass_is_one() {
    for l in [1.0, 4.0, 16.0, 128.0, 1000.0] {
        for rho in [0.0, 0.2, 0.5, 0.9, 0.99, 0.999] {
            let m = super::table::total_mass(&Lee::new(l), rho);
            assert!((m - 1.0).abs() < 8.0 * f64::EPSILON, "L={l} rho={rho}: mass {m}");
        }
    }
}
