#![allow(incomplete_features)]
#![feature(generic_const_exprs)] // needs rust nightly features
#![feature(float_gamma)] // f64::ln_gamma for the phase-noise pdfs (`noise`)

use num_complex::{Complex, Complex64};
use num_traits::float::*;
use ndarray::{Array2, ArrayBase, Ix2, Data};

use model::vieira::{MaskList, Selected};
use std::sync::atomic::AtomicBool;

/// A computation was stopped because its cancel flag was set (e.g. Ctrl-C from Python).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("cancelled")
    }
}

impl std::error::Error for Cancelled {}

pub mod interferogram;
pub mod model;
pub mod noise;
pub mod pad;
#[cfg(test)]
pub(crate) mod testutil;
pub use pad::pad_symmetric;
#[cfg(feature = "burn")]
pub mod parallel;
#[cfg(feature = "gpu")]
pub mod gpu;
#[cfg(feature = "progress")]
pub mod progress;
mod util;

// Implements ${e^\psi z}$
///
/// Calculates $e^{\psi z}$, necessary for $e^{j \gamma(k\_x, k\_y)}$
///
/// Sequential; see `parallel::e_pow_phase` (feature `burn`) for the Burn version.
pub fn e_pow_phase<T: Float, S>(arr: &ArrayBase<S, Ix2>) -> Array2<Complex<T>> where S: Data<Elem = T> {
    arr.mapv(|x| Complex::new(x.cos(), x.sin()))
}

/// $e^{j\psi}$ with $\psi = \arg z$, computed in `T` (as [`interferogram::gen_phase`] then
/// [`e_pow_phase`]) and widened to $\mathbb{C}\_{64}$, the input of
/// [`PreMask::narrow_down`](model::vieira::PreMask::narrow_down).
#[inline]
fn phasor<T: Float>(z: &Complex<T>) -> Complex64 {
    let psi = z.arg();
    Complex64::new(psi.cos().to_f64().unwrap(), psi.sin().to_f64().unwrap())
}

/// Debug header (feature `progress`): window data and image size.
#[cfg(feature = "progress")]
fn report_header<const N: usize, const PP: usize>(window: &MaskList<N, PP>, rows: usize, cols: usize, kind: &str) {
    let (out_r, out_c) = model::vieira::PreMask::<N, PP>::interior(rows, cols);
    eprintln!(
        "[sar_filter {kind}] window N = {N} (e = {}), {} premask windows of {} samples, {} fine windows",
        N / 2, window.pre.num_windows(), window.pre.len(0), window.num_windows()
    );
    eprintln!("[sar_filter {kind}] image {rows} x {cols} -> {out_r} x {out_c} centres ({} pixels)", out_r * out_c);
}

/// Window selection of the refined Lee filter (Lee et al., 2020, Fig. 4) over the whole image.
///
/// Three stages run on the same $e^{j\psi}$ image, computed once:
/// 1. coarse direction: [`PreMask::narrow_down`](model::vieira::PreMask::narrow_down), the best
///    of the 4 premask sectors, which gives the initial window $q\_0$ (and $h\_\Omega$);
/// 2. IDW refinement (eqs. 8–11): [`MaskList::refine_all`] interpolates the direction of every
///    centre from its neighbours on the coarse map and gives $q^\* \in [0, m)$ (see
///    [`refine`](model::vieira::refine));
/// 3. directional vs. omnidirectional: [`MaskList::select`] keeps $q^\*$ or switches to the
///    $5 \times 5$ window $\Omega$ when $h\_\Omega > h\_{q^\*}$ (see [`select`](model::vieira::select)).
///
/// `arr` is the row-major complex image $z$ of shape $(\text{rows}, \text{cols})$, and
/// `window` the $N \times N$ mask set (e.g. `&WINDOW11X11` or `&WINDOW9X9`). With
/// $e = \lfloor N/2 \rfloor$ the half extent, the window centred at column $i$, row $j$ covers
/// $[i - e,\ i + e] \times [j - e,\ j + e]$, so only the centres
///
/// $$i \in [e,\ \text{cols} - e), \qquad j \in [e,\ \text{rows} - e)$$
///
/// keep the whole window inside the image. Those are the pixels visited.
///
/// Returns an array of shape $(\text{rows} - 2e,\ \text{cols} - 2e)$ (empty when the image is
/// smaller than the window), whose element $[r, c]$ belongs to pixel $(j, i) = (r + e,\ c + e)$:
/// a [`Selected`] holding the coarse result, $q^\*$ and the chosen window with its homogeneity.
/// [`sar_filter_same`] pads the input first and returns one result per input pixel.
///
/// Sequential; [`sar_filter_par`] gives the same result in parallel.
pub fn sar_filter<T: Float, const N: usize, const PP: usize>(
    window: &MaskList<N, PP>,
    arr: &[Complex<T>],
    rows: usize,
    cols: usize,
) -> Array2<Selected> {
    sar_filter_cancellable(window, arr, rows, cols, &AtomicBool::new(false)).unwrap()
}

/// [`sar_filter`] that stops with [`Cancelled`] once `cancel` is set.
pub fn sar_filter_cancellable<T: Float, const N: usize, const PP: usize>(
    window: &MaskList<N, PP>,
    arr: &[Complex<T>],
    rows: usize,
    cols: usize,
    cancel: &AtomicBool,
) -> Result<Array2<Selected>, Cancelled> {
    #[cfg(feature = "progress")]
    let t0 = { report_header(window, rows, cols, "sequential"); std::time::Instant::now() };

    let phase = crate::interferogram::gen_phase(arr, rows, cols);
    let z = e_pow_phase(&phase).mapv(|v| Complex64::new(v.re.to_f64().unwrap(), v.im.to_f64().unwrap()));
    let coarse = window.pre.narrow_down_all_cancellable(&z, cancel)?;
    let refined = window.refine_all_cancellable(&coarse, cancel)?;
    let out = window.select_all_cancellable(&z, &coarse, &refined, cancel)?;

    #[cfg(feature = "progress")]
    eprintln!("[sar_filter sequential] total time {:.3?}", t0.elapsed());
    Ok(out)
}

/// Default tile $b\_h \times b\_w$ of [`sar_filter_par`]: $32 \times 64$ centres, an input patch
/// of $\approx 50$ KiB for $N = 11$.
pub const DEFAULT_BLOCK: (usize, usize) = (32, 64);

/// Parallel [`sar_filter`] (rayon), bit-identical results.
///
/// $e^{j\psi}$ is computed in parallel per pixel, then
/// [`PreMask::narrow_down_par`](model::vieira::PreMask::narrow_down_par) processes tiles of
/// `block` $= (b\_h, b\_w)$ centres (see [`DEFAULT_BLOCK`]) on the rayon pool, then
/// [`MaskList::refine_par`] and [`MaskList::select_par`] run one row per task.
pub fn sar_filter_par<T: Float + Send + Sync, const N: usize, const PP: usize>(
    window: &MaskList<N, PP>,
    arr: &[Complex<T>],
    rows: usize,
    cols: usize,
    block: (usize, usize),
) -> Array2<Selected> {
    sar_filter_par_cancellable(window, arr, rows, cols, block, &AtomicBool::new(false)).unwrap()
}

/// [`sar_filter_par`] that stops with [`Cancelled`] once `cancel` is set.
pub fn sar_filter_par_cancellable<T: Float + Send + Sync, const N: usize, const PP: usize>(
    window: &MaskList<N, PP>,
    arr: &[Complex<T>],
    rows: usize,
    cols: usize,
    block: (usize, usize),
    cancel: &AtomicBool,
) -> Result<Array2<Selected>, Cancelled> {
    use rayon::prelude::*;
    #[cfg(feature = "progress")]
    let t0 = { report_header(window, rows, cols, "parallel"); std::time::Instant::now() };

    let z: Vec<Complex64> = arr.par_iter().map(phasor).collect();
    let z = Array2::from_shape_vec((rows, cols), z).expect("Array dimensions do not match input lenght");
    let coarse = window.pre.narrow_down_par_cancellable(&z, block, cancel)?;
    let refined = window.refine_par_cancellable(&coarse, cancel)?;
    let out = window.select_par_cancellable(&z, &coarse, &refined, cancel)?;

    #[cfg(feature = "progress")]
    eprintln!("[sar_filter parallel] total time {:.3?}", t0.elapsed());
    Ok(out)
}

/// Runs `f` on `arr` padded symmetrically by $e = \lfloor N/2 \rfloor$ ([`pad_symmetric`]), so
/// the filter's $(R + 2e - 2e) \times (C + 2e - 2e)$ output has one element per input pixel.
fn same<T: Copy, R>(e: usize, arr: &[Complex<T>], rows: usize, cols: usize, f: impl FnOnce(&[Complex<T>], usize, usize) -> R) -> R {
    let (padded, pr, pc) = pad_symmetric(arr, rows, cols, e);
    f(&padded, pr, pc)
}

/// [`sar_filter`] on the image padded by $e$ ([`pad_symmetric`]): shape $(R, C)$, one result
/// per input pixel. Centres within $e$ of the border see mirrored neighbours.
pub fn sar_filter_same<T: Float, const N: usize, const PP: usize>(
    window: &MaskList<N, PP>,
    arr: &[Complex<T>],
    rows: usize,
    cols: usize,
) -> Array2<Selected> {
    same(N / 2, arr, rows, cols, |a, r, c| sar_filter(window, a, r, c))
}

/// [`sar_filter_par`] on the image padded by $e$: shape $(R, C)$.
pub fn sar_filter_par_same<T: Float + Send + Sync, const N: usize, const PP: usize>(
    window: &MaskList<N, PP>,
    arr: &[Complex<T>],
    rows: usize,
    cols: usize,
    block: (usize, usize),
) -> Array2<Selected> {
    same(N / 2, arr, rows, cols, |a, r, c| sar_filter_par(window, a, r, c, block))
}

/// [`sar_filter_burn`] on the image padded by $e$: shape $(R, C)$.
#[cfg(feature = "burn")]
pub fn sar_filter_burn_same<T: Float + Send + Sync, const N: usize, const PP: usize>(
    window: &MaskList<N, PP>,
    arr: &[Complex<T>],
    rows: usize,
    cols: usize,
    device: &parallel::Device,
) -> Array2<Selected> {
    same(N / 2, arr, rows, cols, |a, r, c| sar_filter_burn(window, a, r, c, device))
}

/// [`gpu::sar_filter_gpu`] on the image padded by $e$: shape $(R, C)$.
#[cfg(feature = "gpu")]
pub fn sar_filter_gpu_same<T: Float + Send + Sync + 'static, const N: usize, const PP: usize>(
    window: &MaskList<N, PP>,
    arr: &[Complex<T>],
    rows: usize,
    cols: usize,
    gpu: &gpu::Gpu,
) -> Array2<Selected> {
    same(N / 2, arr, rows, cols, |a, r, c| gpu::sar_filter_gpu(window, a, r, c, gpu))
}

/// [`sar_filter`] on a Burn `device` (GPU with feature `gpu`) via
/// [`parallel::sar_filter_burn_core`]: one upload of $z$, then $e^{j\psi}$, the coarse map, the
/// IDW refinement and the selection all on the device, and one readback, in $f\_{32}$. Same output
/// layout; see that function for the precision.
///
/// [`gpu::sar_filter_gpu`] (feature `gpu`) is the faster native kernel.
#[cfg(feature = "burn")]
pub fn sar_filter_burn<T: Float + Send + Sync, const N: usize, const PP: usize>(
    window: &MaskList<N, PP>,
    arr: &[Complex<T>],
    rows: usize,
    cols: usize,
    device: &parallel::Device,
) -> Array2<Selected> {
    sar_filter_burn_cancellable(window, arr, rows, cols, device, &AtomicBool::new(false)).unwrap()
}

/// [`sar_filter_burn`] that stops with [`Cancelled`] once `cancel` is set. The GPU kernel
/// itself cannot be interrupted, so the flag is checked before and after it.
#[cfg(feature = "burn")]
pub fn sar_filter_burn_cancellable<T: Float + Send + Sync, const N: usize, const PP: usize>(
    window: &MaskList<N, PP>,
    arr: &[Complex<T>],
    rows: usize,
    cols: usize,
    device: &parallel::Device,
    cancel: &AtomicBool,
) -> Result<Array2<Selected>, Cancelled> {
    let check = || if cancel.load(std::sync::atomic::Ordering::Relaxed) { Err(Cancelled) } else { Ok(()) };
    #[cfg(feature = "progress")]
    let t0 = { report_header(window, rows, cols, "burn"); std::time::Instant::now() };

    check()?;
    let out = parallel::sar_filter_burn_core(window, arr, rows, cols, device);
    check()?;

    #[cfg(feature = "progress")]
    eprintln!("[sar_filter burn] {device:?}: {}, total time {:.3?}",
        progress::Stats::of(out.iter().map(|s| &s.coarse)), t0.elapsed());
    Ok(out)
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

    /// Shape, coverage and per-pixel agreement with `narrow_down` + `select` on the full image.
    fn check<const N: usize, const PP: usize>(w: &MaskList<N, PP>, rows: usize, cols: usize) {
        offsets_in_window(w);
        let e = N / 2;
        let z = fringes(rows, cols);
        let out = sar_filter(w, &z, rows, cols);
        assert_eq!(out.dim(), (rows - 2 * e, cols - 2 * e));

        let psi = interferogram::gen_phase(&z, rows, cols);
        let ez = e_pow_phase(&psi).mapv(|v| Complex64::new(v.re as f64, v.im as f64));
        let coarse = out.mapv(|s| s.coarse);
        let refined = w.refine_all(&coarse);
        assert_eq!(out.mapv(|s| s.refined), refined);
        for ((r, c), sel) in out.indexed_iter() {
            let (i, j) = (c + e, r + e);
            let got = &sel.coarse;
            assert_eq!(*got, w.pre.narrow_down(&ez, i, j), "pixel (col {i}, row {j})");
            assert_eq!(*sel, w.select(&ez, i, j, *got, refined[(r, c)]), "pixel (col {i}, row {j})");
            assert!(sel.window == sel.refined || sel.window == w.omni());

            // All $2PP - 1$ samples of the winning window were valid: none fell outside.
            let mut cnt = 0;
            w.pre.iter_win(got.sector, |dx, dy| {
                let (px, py) = (i as i32 + dx, j as i32 + dy);
                if (0..cols as i32).contains(&px) && (0..rows as i32).contains(&py) { cnt += 1; }
            });
            assert_eq!(cnt, w.pre.len(got.sector));
        }
    }

    /// `sar_filter_par` equals `sar_filter` bit for bit (f32 and f64 input, several tilings).
    #[test]
    fn sar_filter_par_matches_sequential() {
        for (rows, cols) in [(11, 11), (24, 31), (70, 45), (8, 30)] {
            let z = fringes(rows, cols);
            let seq = sar_filter(&WINDOW11X11, &z, rows, cols);
            for block in [(1, 1), (4, 9), DEFAULT_BLOCK, (500, 500)] {
                assert_eq!(sar_filter_par(&WINDOW11X11, &z, rows, cols, block), seq);
            }
            let z64: Vec<Complex<f64>> = z.iter().map(|v| Complex::new(v.re as f64, v.im as f64)).collect();
            assert_eq!(
                sar_filter_par(&WINDOW9X9, &z64, rows, cols, (7, 5)),
                sar_filter(&WINDOW9X9, &z64, rows, cols)
            );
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
        for s in sar_filter(&WINDOW11X11, &z, rows, cols) {
            assert!((s.coarse.magnitude - 1.0).abs() < 1e-12);
            assert!((s.magnitude - 1.0).abs() < 1e-12);
            // $h_q = h_\Omega = 1$ up to rounding: either window is a valid choice.
            assert!(s.window == s.refined || s.window == WINDOW11X11.omni());
        }
    }

    /// `*_same`: shape $(R, C)$, equal to the filter of the explicitly padded image, and
    /// single equals parallel.
    #[test]
    fn same_shape_and_padding() {
        let (rows, cols) = (19, 23);
        let z = fringes(rows, cols);
        let out = sar_filter_same(&WINDOW11X11, &z, rows, cols);
        assert_eq!(out.dim(), (rows, cols));
        let (p, pr, pc) = pad_symmetric(&z, rows, cols, 5);
        assert_eq!(out, sar_filter(&WINDOW11X11, &p, pr, pc));
        assert_eq!(sar_filter_par_same(&WINDOW11X11, &z, rows, cols, DEFAULT_BLOCK), out);
        assert_eq!(sar_filter_same(&WINDOW9X9, &z, rows, cols).dim(), (rows, cols));
        assert_eq!(sar_filter_same(&WINDOW11X11, &z[..0], 0, 0).dim(), (0, 0));
    }
}
