#![allow(incomplete_features)]
#![feature(generic_const_exprs)] // needs rust nightly features
#![feature(float_gamma)] // f64::ln_gamma for the phase-noise pdfs (`noise`)

use num_complex::{Complex, Complex64};
use num_traits::float::*;
use ndarray::{Array2, ArrayBase, Ix2, Data};

use model::select::Selected;
use model::windows::WindowSet;
use model::{coarse, refine, select};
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
/// the coarse step ([`coarse::narrow_down`]).
#[inline]
pub fn phasor<T: Float>(z: &Complex<T>) -> Complex64 {
    let psi = z.arg();
    Complex64::new(psi.cos().to_f64().unwrap(), psi.sin().to_f64().unwrap())
}

/// Debug header (feature `progress`): window data and image size.
#[cfg(feature = "progress")]
fn report_header<W: WindowSet>(window: &W, rows: usize, cols: usize, kind: &str) {
    let (out_r, out_c) = W::interior(rows, cols);
    eprintln!(
        "[sar_filter {kind}] {} windows, N = {} (e = {}), 4 premask windows ({} points read per centre), {} fine windows, IDW {:?}",
        W::NAME, W::SIDE, W::SIDE / 2, window.atoms().len(), window.num_windows(), window.idw_angle()
    );
    eprintln!("[sar_filter {kind}] image {rows} x {cols} -> {out_r} x {out_c} centres ({} pixels)", out_r * out_c);
}

/// Window selection of the refined Lee filter (Lee et al., 2020, Fig. 4) over the whole image.
///
/// Three stages run on the same $e^{j\psi}$ image, computed once:
/// 1. coarse direction: [`coarse::narrow_down_all`], the best of the 4 preprocessing windows,
///    which gives the initial window $q\_0$ (and $h\_\Omega$);
/// 2. IDW refinement (eqs. 8–11): [`refine::refine_all`] interpolates the direction of every
///    centre from its neighbours on the coarse map and gives $q^\* \in [0, m)$, averaging as
///    [`WindowSet::idw_angle`] says;
/// 3. directional vs. omnidirectional: [`select::select_all`] keeps $q^\*$ or switches to the
///    $5 \times 5$ window $\Omega$ when $h\_\Omega > h\_{q^\*}$.
///
/// `arr` is the row-major complex image $z$ of shape $(\text{rows}, \text{cols})$, and
/// `window` any [`WindowSet`] with an $N \times N$ neighbourhood: vieira's `&WINDOW11X11` /
/// `&WINDOW9X9`, the paper's [`&LEE2020`](model::lee::LEE2020), or either wrapped in
/// [`WithIdw`](model::windows::WithIdw) to change the IDW averaging. With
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
pub fn sar_filter<T: Float, W: WindowSet>(
    window: &W,
    arr: &[Complex<T>],
    rows: usize,
    cols: usize,
) -> Array2<Selected> {
    sar_filter_cancellable(window, arr, rows, cols, &AtomicBool::new(false)).unwrap()
}

/// [`sar_filter`] that stops with [`Cancelled`] once `cancel` is set.
pub fn sar_filter_cancellable<T: Float, W: WindowSet>(
    window: &W,
    arr: &[Complex<T>],
    rows: usize,
    cols: usize,
    cancel: &AtomicBool,
) -> Result<Array2<Selected>, Cancelled> {
    #[cfg(feature = "progress")]
    let t0 = { report_header(window, rows, cols, "sequential"); std::time::Instant::now() };

    let phase = crate::interferogram::gen_phase(arr, rows, cols);
    let z = e_pow_phase(&phase).mapv(|v| Complex64::new(v.re.to_f64().unwrap(), v.im.to_f64().unwrap()));
    let coarse = coarse::narrow_down_all_cancellable(window, &z, cancel)?;
    let refined = refine::refine_all_cancellable(window, &coarse, cancel)?;
    let out = select::select_all_cancellable(window, &z, &coarse, &refined, cancel)?;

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
/// [`coarse::narrow_down_par`] processes tiles of `block` $= (b\_h, b\_w)$ centres (see
/// [`DEFAULT_BLOCK`]) on the rayon pool, then [`refine::refine_par`] and [`select::select_par`]
/// run one row per task.
pub fn sar_filter_par<T: Float + Send + Sync, W: WindowSet>(
    window: &W,
    arr: &[Complex<T>],
    rows: usize,
    cols: usize,
    block: (usize, usize),
) -> Array2<Selected> {
    sar_filter_par_cancellable(window, arr, rows, cols, block, &AtomicBool::new(false)).unwrap()
}

/// [`sar_filter_par`] that stops with [`Cancelled`] once `cancel` is set.
pub fn sar_filter_par_cancellable<T: Float + Send + Sync, W: WindowSet>(
    window: &W,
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
    let coarse = coarse::narrow_down_par_cancellable(window, &z, block, cancel)?;
    let refined = refine::refine_par_cancellable(window, &coarse, cancel)?;
    let out = select::select_par_cancellable(window, &z, &coarse, &refined, cancel)?;

    #[cfg(feature = "progress")]
    eprintln!("[sar_filter parallel] total time {:.3?}", t0.elapsed());
    Ok(out)
}

/// Options of the full filter ([`lee2020_filter`]) besides the windows and the noise model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FilterOptions {
    /// Side $K$ of the centre revision ([`revise_sized`](model::lee::revise::revise_sized),
    /// Sec. II-B): $K \in \{3, 5, 7, 9, 11\}$, at most the window side $N$; `None` skips the
    /// revision ($\tilde\psi\_c = \psi\_c$). Default $3$, as the paper.
    pub revise: Option<usize>,
    /// Trim $t$ of the revision; `None` is $\lfloor K^2/4 \rfloor$ (the paper's rule for $3 \times 3$).
    pub trim: Option<usize>,
    /// Which centre phase eq. 6 filters ([`CentreValue`](model::mmse::CentreValue)); default the
    /// revised centre (lower error in every case of `filter_validation.md`, one 3×3 pass).
    pub centre: model::mmse::CentreValue,
    /// Anchor, sigma-range centre and plane of the local mean
    /// ([`MmseVariant`](model::mmse::MmseVariant)); default the complex-plane mean around $\varphi\_0$.
    pub variant: model::mmse::MmseVariant,
}

impl Default for FilterOptions {
    fn default() -> Self {
        Self { revise: Some(3), trim: None, centre: model::mmse::CentreValue::Revised, variant: model::mmse::MmseVariant::Complex }
    }
}

/// Phase $\psi = \arg z$ in $f\_{64}$ (sequential or rayon; same values).
fn phase_f64<T: Float + Send + Sync>(arr: &[Complex<T>], rows: usize, cols: usize, par: bool) -> Array2<f64> {
    use rayon::prelude::*;
    let f = |z: &Complex<T>| z.arg().to_f64().unwrap();
    let v: Vec<f64> = if par { arr.par_iter().map(f).collect() } else { arr.iter().map(f).collect() };
    Array2::from_shape_vec((rows, cols), v).expect("Array dimensions do not match input lenght")
}

/// The full refined InSAR filter of Lee et al. (2020), on the CPU:
///
/// 1. $\psi = \arg z$;
/// 2. revised centre $\tilde\psi\_c$ ([`revise_sized`](model::lee::revise::revise_sized), Sec. II-B),
///    computed only when the variant or [`FilterOptions::centre`] uses it;
/// 3. window selection (as [`sar_filter`]: coarse step, IDW, directional vs. $\Omega$), on the
///    same $e^{j\psi}$ the MMSE stage reads;
/// 4. sigma range and MMSE ([`mmse`](model::mmse), eqs. 3–7) with $(\psi\_\xi, \sigma\_v^2)$ from
///    `noise` at $\vert\rho\vert$ = the `coherence` raster (row-major, $R \times C$) or, when `None`,
///    the homogeneity $h\_{\hat q}$ of the chosen window.
///
/// Returns shape $(R - 2e, C - 2e)$ ([`Filtered`](model::mmse::Filtered): $\hat\psi\_x$, $b$,
/// $\vert\rho\vert$, kept pixels); [`lee2020_filter_same`] pads first for an $(R, C)$ result.
/// Sequential; [`lee2020_filter_par`] gives the same result in parallel, and
/// `gpu::lee2020_filter_gpu` (feature `gpu`) the whole filter on the GPU in $f\_{32}$.
///
/// # Panics
///
/// If `coherence` has the wrong length, or the revision side is unsupported or larger than $N$.
pub fn lee2020_filter<T: Float + Send + Sync, W: WindowSet>(
    window: &W,
    arr: &[Complex<T>],
    coherence: Option<&[f64]>,
    rows: usize,
    cols: usize,
    noise: &noise::NoiseStats,
    opts: &FilterOptions,
) -> Array2<model::mmse::Filtered> {
    lee2020_filter_cancellable(window, arr, coherence, rows, cols, noise, opts, false, &AtomicBool::new(false)).unwrap()
}

/// Parallel [`lee2020_filter`] (rayon), bit-identical results.
pub fn lee2020_filter_par<T: Float + Send + Sync, W: WindowSet>(
    window: &W,
    arr: &[Complex<T>],
    coherence: Option<&[f64]>,
    rows: usize,
    cols: usize,
    noise: &noise::NoiseStats,
    opts: &FilterOptions,
) -> Array2<model::mmse::Filtered> {
    lee2020_filter_cancellable(window, arr, coherence, rows, cols, noise, opts, true, &AtomicBool::new(false)).unwrap()
}

/// [`lee2020_filter`] (`parallel = false`) or [`lee2020_filter_par`] (`true`) that stops with
/// [`Cancelled`] once `cancel` is set.
#[allow(clippy::too_many_arguments)]
pub fn lee2020_filter_cancellable<T: Float + Send + Sync, W: WindowSet>(
    window: &W,
    arr: &[Complex<T>],
    coherence: Option<&[f64]>,
    rows: usize,
    cols: usize,
    noise: &noise::NoiseStats,
    opts: &FilterOptions,
    parallel: bool,
    cancel: &AtomicBool,
) -> Result<Array2<model::mmse::Filtered>, Cancelled> {
    use model::mmse;
    if let Some(c) = coherence {
        assert_eq!(c.len(), rows * cols, "coherence raster must have rows * cols elements");
    }
    if let Some(k) = opts.revise {
        assert!(k <= W::SIDE, "revision side {k} exceeds the window side {}", W::SIDE);
    }
    let psi = phase_f64(arr, rows, cols, parallel);
    let u: Vec<Complex64> = if parallel {
        use rayon::prelude::*;
        arr.par_iter().map(phasor).collect()
    } else {
        arr.iter().map(phasor).collect()
    };
    let u = Array2::from_shape_vec((rows, cols), u).unwrap();
    let needs_revision = opts.variant.uses_revised_centre() || opts.centre == mmse::CentreValue::Revised;
    let revised = match opts.revise {
        Some(k) if needs_revision => Some(model::lee::revise::revise_sized(psi.view(), k, opts.trim, parallel, cancel)?.0),
        _ => None,
    };
    let selected = if parallel {
        let coarse = coarse::narrow_down_par_cancellable(window, &u, DEFAULT_BLOCK, cancel)?;
        let refined = refine::refine_par_cancellable(window, &coarse, cancel)?;
        select::select_par_cancellable(window, &u, &coarse, &refined, cancel)?
    } else {
        let coarse = coarse::narrow_down_all_cancellable(window, &u, cancel)?;
        let refined = refine::refine_all_cancellable(window, &coarse, cancel)?;
        select::select_all_cancellable(window, &u, &coarse, &refined, cancel)?
    };
    let inp = mmse::MmseInput {
        psi: psi.view(),
        phasors: u.view(),
        reference: revised.as_ref().map_or(psi.view(), |r| r.view()),
        coherence: coherence.map(|c| ndarray::ArrayView2::from_shape((rows, cols), c).unwrap()),
    };
    if parallel {
        mmse::mmse_par_cancellable(window, inp, &selected, noise, opts.centre, opts.variant, cancel)
    } else {
        mmse::mmse_all_cancellable(window, inp, &selected, noise, opts.centre, opts.variant, cancel)
    }
}

/// [`lee2020_filter`] / [`lee2020_filter_par`] on the image (and coherence raster) padded by $e$
/// ([`pad_symmetric`]): shape $(R, C)$, one result per input pixel.
#[allow(clippy::too_many_arguments)]
pub fn lee2020_filter_same<T: Float + Send + Sync, W: WindowSet>(
    window: &W,
    arr: &[Complex<T>],
    coherence: Option<&[f64]>,
    rows: usize,
    cols: usize,
    noise: &noise::NoiseStats,
    opts: &FilterOptions,
    parallel: bool,
) -> Array2<model::mmse::Filtered> {
    let e = W::SIDE / 2;
    let (padded, pr, pc) = pad_symmetric(arr, rows, cols, e);
    let coh = coherence.map(|c| pad_symmetric(c, rows, cols, e).0);
    lee2020_filter_cancellable(window, &padded, coh.as_deref(), pr, pc, noise, opts, parallel, &AtomicBool::new(false)).unwrap()
}

/// Runs `f` on `arr` padded symmetrically by $e = \lfloor N/2 \rfloor$ ([`pad_symmetric`]), so
/// the filter's $(R + 2e - 2e) \times (C + 2e - 2e)$ output has one element per input pixel.
fn same<T: Copy, R>(e: usize, arr: &[Complex<T>], rows: usize, cols: usize, f: impl FnOnce(&[Complex<T>], usize, usize) -> R) -> R {
    let (padded, pr, pc) = pad_symmetric(arr, rows, cols, e);
    f(&padded, pr, pc)
}

/// [`sar_filter`] on the image padded by $e$ ([`pad_symmetric`]): shape $(R, C)$, one result
/// per input pixel. Centres within $e$ of the border see mirrored neighbours.
pub fn sar_filter_same<T: Float, W: WindowSet>(
    window: &W,
    arr: &[Complex<T>],
    rows: usize,
    cols: usize,
) -> Array2<Selected> {
    same(W::SIDE / 2, arr, rows, cols, |a, r, c| sar_filter(window, a, r, c))
}

/// [`sar_filter_par`] on the image padded by $e$: shape $(R, C)$.
pub fn sar_filter_par_same<T: Float + Send + Sync, W: WindowSet>(
    window: &W,
    arr: &[Complex<T>],
    rows: usize,
    cols: usize,
    block: (usize, usize),
) -> Array2<Selected> {
    same(W::SIDE / 2, arr, rows, cols, |a, r, c| sar_filter_par(window, a, r, c, block))
}

/// [`sar_filter_burn`] on the image padded by $e$: shape $(R, C)$.
#[cfg(feature = "burn")]
pub fn sar_filter_burn_same<T: Float + Send + Sync, W: WindowSet>(
    window: &W,
    arr: &[Complex<T>],
    rows: usize,
    cols: usize,
    device: &parallel::Device,
) -> Array2<Selected> {
    same(W::SIDE / 2, arr, rows, cols, |a, r, c| sar_filter_burn(window, a, r, c, device))
}

/// [`gpu::sar_filter_gpu`] on the image padded by $e$: shape $(R, C)$.
#[cfg(feature = "gpu")]
pub fn sar_filter_gpu_same<T: Float + Send + Sync + 'static, W: WindowSet>(
    window: &W,
    arr: &[Complex<T>],
    rows: usize,
    cols: usize,
    gpu: &gpu::Gpu,
) -> Array2<Selected> {
    same(W::SIDE / 2, arr, rows, cols, |a, r, c| gpu::sar_filter_gpu(window, a, r, c, gpu))
}

/// [`sar_filter`] on a Burn `device` (GPU with feature `gpu`) via
/// [`parallel::sar_filter_burn_core`]: one upload of $z$, then $e^{j\psi}$, the coarse map, the
/// IDW refinement and the selection all on the device, and one readback, in $f\_{32}$. Same output
/// layout; see that function for the precision.
///
/// [`gpu::sar_filter_gpu`] (feature `gpu`) is the faster native kernel.
#[cfg(feature = "burn")]
pub fn sar_filter_burn<T: Float + Send + Sync, W: WindowSet>(
    window: &W,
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
pub fn sar_filter_burn_cancellable<T: Float + Send + Sync, W: WindowSet>(
    window: &W,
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
    use model::vieira::{MaskList, WINDOW11X11, WINDOW9X9};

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
