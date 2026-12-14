#![allow(incomplete_features)]
#![feature(generic_const_exprs)] // needs rust nightly features

use num_complex::{Complex, Complex64};
use num_traits::float::*;
use ndarray::{Array2, ArrayBase, Ix2, Data};

use model::vieira::{MaskList, Narrowed};

pub mod interferogram;
pub mod model;
#[cfg(feature = "burn")]
pub mod parallel;
mod util;

// Implements ${e^\psi z}$
///
/// Calculates $e^{\psi z}$, necessary for $e^{j \gamma \(kx, ky\)}$
///
/// Sequential; see `parallel::e_pow_phase` (feature `burn`) for the Burn version.
pub fn e_pow_phase<T: Float, S>(arr: &ArrayBase<S, Ix2>) -> Array2<Complex<T>> where S: Data<Elem = T> {
    arr.mapv(|x| Complex::new(x.cos(), x.sin()))
}

/// Coarse (premask) direction selection of the refined Lee filter over the whole image.
///
/// `arr` is the row-major complex image $z$ of shape $(\text{rows}, \text{cols})$, and
/// `window` the $N \times N$ mask set (e.g. `&WINDOW11X11` or `&WINDOW9X9`). With
/// $e = \lfloor N/2 \rfloor$ the half extent, the window centred at column $i$, row $j$ covers
/// $[i - e,\ i + e] \times [j - e,\ j + e]$, so only the centres
///
/// $$i \in [e,\ \text{cols} - e), \qquad j \in [e,\ \text{rows} - e)$$
///
/// keep the whole window inside the image. Those are the pixels visited, and for each one
/// [`PreMask::narrow_down`](model::vieira::PreMask::narrow_down) picks the sector maximising
/// $\vert \langle e^{j\psi_z} \rangle \vert$ on $e^{j\psi}$, with $\psi = \arg z$.
///
/// Returns an array of shape $(\text{rows} - 2e,\ \text{cols} - 2e)$ (empty when the image is
/// smaller than the window), whose element $[r, c]$ belongs to pixel $(j, i) = (r + e,\ c + e)$.
pub fn sar_filter<T: Float, const N: usize, const PP: usize>(
    window: &MaskList<N, PP>,
    arr: &[Complex<T>],
    rows: usize,
    cols: usize,
) -> Array2<Narrowed> {
    let phase = crate::interferogram::gen_phase(arr, rows, cols);
    let e_pow_ph = e_pow_phase(&phase);

    // $e = \lfloor N/2 \rfloor$; saturating so images smaller than the window yield an empty result.
    let e = N / 2;
    let (out_rows, out_cols) = (rows.saturating_sub(2 * e), cols.saturating_sub(2 * e));

    Array2::from_shape_fn((out_rows, out_cols), |(r, c)| {
        // Centre $(i, j)$ = (column, row) in image coordinates.
        let (i, j) = (c + e, r + e);
        window.pre.narrow_down_with(|dx, dy| {
            // $\vert \Delta x \vert, \vert \Delta y \vert \le e$, so this is always inside the image.
            let px = i.checked_add_signed(dx as isize)?;
            let py = j.checked_add_signed(dy as isize)?;
            let v = e_pow_ph.get((py, px))?;
            Some(Complex64::new(v.re.to_f64()?, v.im.to_f64()?))
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use model::vieira::{WINDOW11X11, WINDOW9X9};

    /// Smooth fringe pattern $z(x, y) = e^{j(0.7x + 0.3y + 0.05xy)}$ with varying amplitude.
    fn fringes(rows: usize, cols: usize) -> Vec<Complex<f32>> {
        (0..rows * cols)
            .map(|k| {
                let (x, y) = ((k % cols) as f32, (k / cols) as f32);
                Complex::from_polar(1.0 + 0.1 * x, 0.7 * x + 0.3 * y + 0.05 * x * y)
            })
            .collect()
    }

    /// Every premask offset lies in $[-e, e]^2$, so the visited centres never read outside.
    fn offsets_in_window<const N: usize, const PP: usize>(w: &MaskList<N, PP>) {
        let e = (N / 2) as i32;
        for s in 0..w.pre.num_windows() {
            w.pre.iter_win(s, |dx, dy| assert!(dx.abs() <= e && dy.abs() <= e, "({dx}, {dy}) outside N={N}"));
        }
    }

    /// Shape, coverage and per-pixel agreement with `narrow_down` on the full image.
    fn check<const N: usize, const PP: usize>(w: &MaskList<N, PP>, rows: usize, cols: usize) {
        offsets_in_window(w);
        let e = N / 2;
        let z = fringes(rows, cols);
        let out = sar_filter(w, &z, rows, cols);
        assert_eq!(out.dim(), (rows - 2 * e, cols - 2 * e));

        let psi = interferogram::gen_phase(&z, rows, cols);
        let ez = e_pow_phase(&psi).mapv(|v| Complex64::new(v.re as f64, v.im as f64));
        for ((r, c), got) in out.indexed_iter() {
            let (i, j) = (c + e, r + e);
            assert_eq!(*got, w.pre.narrow_down(&ez, i, j), "pixel (col {i}, row {j})");

            // All $2PP - 1$ samples of the winning window were valid: none fell outside.
            let mut cnt = 0;
            w.pre.iter_win(got.sector, |dx, dy| {
                let (px, py) = (i as i32 + dx, j as i32 + dy);
                if (0..cols as i32).contains(&px) && (0..rows as i32).contains(&py) { cnt += 1; }
            });
            assert_eq!(cnt, w.pre.len(got.sector));
        }
    }

    #[test]
    fn sar_filter_11x11() { check(&WINDOW11X11, 24, 31); }

    #[test]
    fn sar_filter_9x9() { check(&WINDOW9X9, 24, 31); }

    #[test]
    fn sar_filter_exact_window_size() {
        // rows = cols = N: exactly one centre, the middle pixel.
        check(&WINDOW11X11, 11, 11);
        check(&WINDOW9X9, 9, 9);
    }

    #[test]
    fn sar_filter_smaller_than_window_is_empty() {
        let z = fringes(10, 40);
        assert_eq!(sar_filter(&WINDOW11X11, &z, 10, 40).dim(), (0, 30));
        assert_eq!(sar_filter(&WINDOW11X11, &z[..0], 0, 0).dim(), (0, 0));
    }

    #[test]
    fn sar_filter_coherent_sector() {
        // Constant phase: every window is fully coherent, $\vert \langle e^{j\psi} \rangle \vert = 1$.
        let (rows, cols) = (15, 15);
        let z = vec![Complex::new(0.5f64, 0.5); rows * cols];
        for n in sar_filter(&WINDOW11X11, &z, rows, cols) {
            assert!((n.magnitude - 1.0).abs() < 1e-12);
        }
    }
}
