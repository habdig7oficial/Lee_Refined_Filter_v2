//! Test helpers shared by the backends: comparison of an $f\_{32}$ backend (Burn, native GPU)
//! with the $f\_{64}$ CPU pipeline, where a differing **decision** is only accepted when the CPU
//! shows the near-tie that explains it.

use ndarray::Array2;
use num_complex::{Complex, Complex64};

use crate::model::refine::{idw_direction, max_map, IDW_THRESHOLD};
use crate::model::select::Selected;
use crate::model::windows::WindowSet;

/// Deterministic pseudo-random sequence in $[-1, 1)$.
pub(crate) fn lcg(seed: &mut u64) -> f64 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

/// Noisy curved fringes $z = A e^{j\psi}$, random amplitude $A$: every decision of the filter
/// gets exercised (several sectors, refined directions, $\Omega$ and strips).
pub(crate) fn noisy_fringes(rows: usize, cols: usize, seed: u64) -> Vec<Complex<f32>> {
    let mut s = seed;
    (0..rows * cols)
        .map(|k| {
            let (x, y) = ((k % cols) as f64, (k / cols) as f64);
            let a = 0.1 + 5.0 * (lcg(&mut s) + 1.0);
            let psi = 0.5 * x - 0.25 * y + 0.01 * x * y + 0.9 * lcg(&mut s);
            let z = Complex64::from_polar(a, psi);
            Complex::new(z.re as f32, z.im as f32)
        })
        .collect()
}

/// Asserts that `got` (an $f\_{32}$ backend) matches the $f\_{64}$ CPU [`crate::sar_filter`] on
/// `z`:
///
/// * $h$ and $h\_\Omega^2$ of the coarse step always within `tol`;
/// * a different **sector** only where the CPU's winning and the other sector's $h^2$ are within
///   `tol` (a tie);
/// * a different **$q^\*$** only where the CPU's IDW is a near-tie: a neighbour's sector already
///   differs, a neighbour's $h$ is within `tol` of the threshold $0.3\\,\mathrm{Max}$, or
///   $\hat\gamma m / \pi$ is within $10^{-3}$ of a rounding boundary (either IDW mode);
/// * a different **window** ($\Omega$ vs. strip) only where $h\_\Omega^2 \approx h\_{q^\*}^2$;
/// * otherwise the selected magnitude within `tol`;
///
/// and that at most 2 % of the centres differ at all. Returns the number of differing
/// (sector, $q^\*$, window) decisions.
pub(crate) fn assert_matches_cpu<W: WindowSet>(
    m: &W,
    z: &[Complex<f32>],
    rows: usize,
    cols: usize,
    got: &Array2<Selected>,
    tol: f64,
) -> (usize, usize, usize) {
    let e = W::SIDE / 2;
    let cpu = crate::sar_filter(m, z, rows, cols);
    assert_eq!(got.dim(), cpu.dim());
    if cpu.is_empty() {
        return (0, 0, 0);
    }
    let psi = crate::interferogram::gen_phase(z, rows, cols);
    let u = crate::e_pow_phase(&psi).mapv(|v| Complex64::new(v.re as f64, v.im as f64));
    let coarse = cpu.mapv(|s| s.coarse);
    let maxes = max_map(coarse.view(), e);
    let e2 = m.sector_phasors(m.idw_angle());
    let (out_r, out_c) = cpu.dim();
    let h2 = |it: &dyn Fn(&mut dyn FnMut(i32, i32)), i: usize, j: usize| {
        let (mut s, mut n) = (Complex64::new(0.0, 0.0), 0.0);
        it(&mut |dx, dy| {
            s += u[((j as i32 + dy) as usize, (i as i32 + dx) as usize)];
            n += 1.0;
        });
        s.norm_sqr() / (n * n)
    };
    let (mut ds, mut dq, mut dw) = (0, 0, 0);
    for (((r, c), a), b) in cpu.indexed_iter().zip(got.iter()) {
        let (i, j) = (c + e, r + e);
        assert!((a.coarse.magnitude - b.coarse.magnitude).abs() < tol, "({r},{c}) h: {a:?} vs {b:?}");
        assert!((a.coarse.omni_h2 - b.coarse.omni_h2).abs() < tol, "({r},{c}) h_omega: {a:?} vs {b:?}");
        if a.coarse.sector != b.coarse.sector {
            let pa = h2(&|f| m.pre_iter(a.coarse.sector, f), i, j);
            let pb = h2(&|f| m.pre_iter(b.coarse.sector, f), i, j);
            assert!(pa - pb < tol, "({r},{c}) sector {} vs {}: h^2 {pa} vs {pb}", a.coarse.sector, b.coarse.sector);
            ds += 1;
            continue;
        }
        if a.refined != b.refined {
            let (y0, y1, x0, x1) = (r.saturating_sub(e), (r + e).min(out_r - 1), c.saturating_sub(e), (c + e).min(out_c - 1));
            let thr = IDW_THRESHOLD * maxes[(r, c)];
            let mut neighbour_tie = false;
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let (ca, cb) = (cpu[(y, x)].coarse, got[(y, x)].coarse);
                    neighbour_tie |= ca.sector != cb.sector || (ca.magnitude - thr).abs() < tol;
                }
            }
            let t = idw_direction(m, coarse.view(), maxes[(r, c)], &e2, r, c).unwrap_or(0.0);
            let rounding_tie = ((t - t.floor()) - 0.5).abs() < 1e-3;
            assert!(neighbour_tie || rounding_tie, "({r},{c}) q*: {} vs {} (t = {t})", a.refined, b.refined);
            dq += 1;
            continue;
        }
        if a.window != b.window {
            let hq = h2(&|f| m.iter_win(a.refined, f), i, j);
            assert!((a.coarse.omni_h2 - hq).abs() < tol, "({r},{c}) window: omni {} vs strip {hq}", a.coarse.omni_h2);
            dw += 1;
            continue;
        }
        assert!((a.magnitude - b.magnitude).abs() < tol, "({r},{c}) magnitude: {a:?} vs {b:?}");
    }
    let n = cpu.len();
    assert!((ds + dq + dw) * 100 <= 2 * n.max(50), "{ds} sector + {dq} q* + {dw} window near-ties of {n}");
    (ds, dq, dw)
}
