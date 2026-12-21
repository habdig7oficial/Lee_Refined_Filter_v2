//! Local fringe rate $\hat k$ (rad/px): how fast the phase changes around a centre, the second
//! input of the adaptive strip width ([`StripRule`](super::windows::StripRule)).
//!
//! For a centre $c$ and its $N \times N$ window $W$ ($e = \lfloor N/2 \rfloor$), with
//! $u = e^{j\psi}$:
//!
//! $$S\_x = \sum\_{\substack{(x, y) \in W \\\\ (x + 1, y) \in W}} u\_{x+1, y}\\, \bar u\_{x, y}, \qquad
//!   S\_y = \sum\_{\substack{(x, y) \in W \\\\ (x, y + 1) \in W}} u\_{x, y+1}\\, \bar u\_{x, y}, \qquad
//!   \hat k = \sqrt{(\arg S\_x)^2 + (\arg S\_y)^2},$$
//!
//! $N(N - 1)$ neighbour pairs per direction, all inside the window (no extra margin).
//! $\arg S\_x$ is the mean phase step along $x$ (the phasor average of the steps, so it is not
//! biased by wrapping), and $\hat k$ the magnitude of the local phase gradient, in $[0, \pi\sqrt 2]$.
//! A sum of exactly $0$ gives $\arg = 0$.
//!
//! **Noise.** At low coherence the steps are mostly noise and $\vert S \vert$ is small, so $\hat k$
//! is unreliable and can be large; the strip-width table is calibrated on simulated data with
//! exactly this estimator, so that case is learnt as such (it maps to wide strips).
//!
//! # Cost
//!
//! [`fringe_map`] evaluates every centre with separable sums: the pair products
//! $D\_x = u\_{x+1}\bar u\_x$, $D\_y = u\_{y+1}\bar u\_y$ once per pixel, then row sums of $N - 1$ resp.
//! $N$ products, then column sums of $N$ resp. $N - 1$ row sums: about $4N$ complex additions per
//! centre instead of $2N(N - 1)$ products. Each sum is formed afresh in a fixed order (no running
//! sums), so the sequential and parallel versions are bit-identical; [`fringe_at`] (direct, another
//! order) agrees to rounding.

use std::sync::atomic::{AtomicBool, Ordering};

use ndarray::{Array2, ArrayView2};
use num_complex::Complex64;
use rayon::prelude::*;

use crate::Cancelled;

#[inline(always)]
fn arg0(z: Complex64) -> f64 {
    z.im.atan2(z.re) // atan2(0, 0) = 0
}

/// $\hat k$ at column `i`, row `j` from the $N \times N$ window ($e = N/2$), summed directly.
///
/// # Panics
///
/// If the window leaves `u`.
pub fn fringe_at(u: &ArrayView2<Complex64>, i: usize, j: usize, e: usize) -> f64 {
    let (rows, cols) = u.dim();
    assert!(i >= e && j >= e && i + e < cols && j + e < rows, "window centred at ({i}, {j}) leaves the image");
    let (mut sx, mut sy) = (Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0));
    for y in j - e..=j + e {
        for x in i - e..=i + e {
            if x < i + e {
                sx += u[(y, x + 1)] * u[(y, x)].conj();
            }
            if y < j + e {
                sy += u[(y + 1, x)] * u[(y, x)].conj();
            }
        }
    }
    arg0(sx).hypot(arg0(sy))
}

/// $\hat k$ for every centre whose $N \times N$ window fits: shape $(R - 2e, C - 2e)$, element
/// $[a, b]$ at pixel $(a + e, b + e)$. `parallel` uses rayon (same values).
pub fn fringe_map(u: &ArrayView2<Complex64>, e: usize, parallel: bool, cancel: &AtomicBool) -> Result<Array2<f64>, Cancelled> {
    let (rows, cols) = u.dim();
    let (out_r, out_c) = (rows.saturating_sub(2 * e), cols.saturating_sub(2 * e));
    if out_r == 0 || out_c == 0 {
        return Ok(Array2::zeros((out_r, out_c)));
    }
    let n = 2 * e + 1;
    // Row sums, one input row each: hx[y][c] = sum_{t < n-1} u[y][c+t+1] conj u[y][c+t],
    // hy[y][c] = sum_{t < n} u[y+1][c+t] conj u[y][c+t] (y < rows - 1).
    let row_sums = |y: usize| -> (Vec<Complex64>, Vec<Complex64>) {
        let r = u.row(y);
        let hx = (0..out_c).map(|c| (0..n - 1).fold(Complex64::new(0.0, 0.0), |a, t| a + r[c + t + 1] * r[c + t].conj())).collect();
        let hy = if y + 1 < rows {
            let r1 = u.row(y + 1);
            (0..out_c).map(|c| (0..n).fold(Complex64::new(0.0, 0.0), |a, t| a + r1[c + t] * r[c + t].conj())).collect()
        } else {
            Vec::new()
        };
        (hx, hy)
    };
    let sums: Vec<(Vec<Complex64>, Vec<Complex64>)> = if parallel {
        (0..rows).into_par_iter().map(row_sums).collect()
    } else {
        (0..rows).map(row_sums).collect()
    };
    if cancel.load(Ordering::Relaxed) {
        return Err(Cancelled);
    }
    let out_row = |a: usize, dst: &mut [f64]| {
        for (c, d) in dst.iter_mut().enumerate() {
            let sx = (a..a + n).fold(Complex64::new(0.0, 0.0), |s, y| s + sums[y].0[c]);
            let sy = (a..a + n - 1).fold(Complex64::new(0.0, 0.0), |s, y| s + sums[y].1[c]);
            *d = arg0(sx).hypot(arg0(sy));
        }
    };
    let mut out = Array2::zeros((out_r, out_c));
    let flat = out.as_slice_mut().unwrap();
    if parallel {
        flat.par_chunks_mut(out_c).enumerate().for_each(|(a, dst)| out_row(a, dst));
    } else {
        flat.chunks_mut(out_c).enumerate().for_each(|(a, dst)| out_row(a, dst));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn ramp(rows: usize, cols: usize, kx: f64, ky: f64) -> Array2<Complex64> {
        Array2::from_shape_fn((rows, cols), |(y, x)| Complex64::from_polar(1.0, kx * x as f64 + ky * y as f64))
    }

    /// Theory: on a plane $\psi = k\_x x + k\_y y$ every step is exactly $(k\_x, k\_y)$ (wrapped),
    /// so $\hat k = \sqrt{k\_x^2 + k\_y^2}$ for steps below $\pi$; a larger step aliases to $2\pi - k$.
    #[test]
    fn plane_gives_its_gradient() {
        for (kx, ky) in [(0.0, 0.0), (0.3, 0.0), (0.0, -0.7), (0.4, 0.25), (-1.2, 0.9), (2.5, 0.0)] {
            let u = ramp(20, 23, kx, ky);
            let m = fringe_map(&u.view(), 4, false, &AtomicBool::new(false)).unwrap();
            for &k in &m {
                assert!((k - f64::hypot(kx, ky)).abs() < 1e-9, "({kx}, {ky}): {k}");
            }
        }
        // a step above pi aliases to 2 pi - k
        let u = ramp(12, 12, 4.0, 0.0);
        assert!((fringe_at(&u.view(), 5, 5, 4) - (2.0 * PI - 4.0)).abs() < 1e-9);
    }

    /// Constant phase: $\hat k = 0$; the map has the interior shape and matches the direct sum.
    #[test]
    fn map_matches_direct_and_is_bit_identical_in_parallel() {
        let mut s = 3u64;
        let u = Array2::from_shape_fn((31, 40), |(y, x)| {
            let n = crate::testutil::lcg(&mut s);
            Complex64::from_polar(1.0, 0.2 * x as f64 - 0.1 * y as f64 + 1.5 * n)
        });
        for e in [1, 4, 5] {
            let stop = AtomicBool::new(false);
            let a = fringe_map(&u.view(), e, false, &stop).unwrap();
            let b = fringe_map(&u.view(), e, true, &stop).unwrap();
            assert_eq!(a, b);
            assert_eq!(a.dim(), (31 - 2 * e, 40 - 2 * e));
            for ((r, c), &k) in a.indexed_iter() {
                assert!((k - fringe_at(&u.view(), c + e, r + e, e)).abs() < 1e-12);
            }
        }
        let z = fringe_map(&Array2::from_elem((9, 9), Complex64::new(0.6, 0.8)).view(), 4, false, &AtomicBool::new(false)).unwrap();
        assert_eq!(z[(0, 0)], 0.0);
        assert_eq!(fringe_map(&u.view(), 20, false, &AtomicBool::new(false)).unwrap().dim(), (0, 0));
    }
}
