//! Directional vs. omnidirectional window selection, (Lee et al., 2020), Sec. III and Fig. 4.
//!
//! The directional windows follow the fringes, which suits slopes. In locally flat,
//! homogeneous areas the $5 \times 5$ omnidirectional window $\Omega$ (Fig. 3) averages more
//! evenly. For each centre $c = (i, j)$, with the directional window $q$ already chosen, both
//! candidates are scored by their homogeneity
//!
//! $$h\_q(c) = \big\vert \langle e^{j\psi\_z} \rangle\_{S\_1(\theta\_q)} \big\vert, \qquad
//!   h\_\Omega(c) = \big\vert \langle e^{j\psi\_z} \rangle\_{\Omega} \big\vert,$$
//!
//! ($h = 1$ when every phase in the window is equal, $h \to 0$ when they are uniformly
//! distributed). The window used for the MMSE is then
//!
//! $$\hat q(c) = \begin{cases} q\_\Omega & h\_\Omega(c) > h\_q(c) \\\\ q & \text{otherwise} \end{cases}$$
//!
//! (the "$\vert \langle e^{j\psi\_z} \rangle \vert \lt  \vert \langle e^{j\psi\_z} \rangle \vert\_{max}$"
//! diamond of Fig. 4; exact ties keep the directional window. In flat areas
//! $h\_q \approx h\_\Omega \approx 1$ and the winner is decided by rounding, which is harmless
//! because both windows are equally homogeneous there). The comparison is made on
//! $h^2 = \vert \Sigma \vert^2 / \vert W \vert^2$, so only one square root is taken, for the winner.
//!
//! $h\_{\hat q}$ is kept in [`Selected::magnitude`]: it is the local coherence estimate
//! $\vert \hat\rho \vert$ used by the sigma / MMSE steps when no coherence raster is given.
//!
//! # Where $h\_\Omega$ comes from
//!
//! $\Sigma\_\Omega$ does not depend on $q$, so [`PreMask::narrow_down`] accumulates it while the
//! $N \times N$ neighbourhood is already in cache and stores $h\_\Omega^2$ in
//! [`Narrowed::omni_h2`]. The selection itself only sums the directional strip.
//!
//! # Input reuse
//!
//! The kernel reads the same $z = e^{j\psi}$ image that [`PreMask::narrow_down`] used, which
//! each backend has already computed (single: `gen_phase` + `e_pow_phase`; cpu: rayon `phasor`;
//! gpu: see `parallel::select_burn`). Nothing is recomputed.
//!
//! # Directional window
//!
//! $q$ is the refined window $q^\*$ of the IDW step ([`refine`](super::refine)), passed in
//! explicitly as a map. Passing `coarse.mapv(|n| n.window)` instead selects on the initial
//! window $q\_0$ (the coarse-only variant).

use ndarray::{Array2, ArrayBase, ArrayView2, Data, Ix2};
use num_complex::Complex64;
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};

use super::{MaskList, Narrowed, PreMask};
use crate::Cancelled;

/// Output of the window selection for one centre.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Selected {
    /// Coarse result ([`PreMask::narrow_down`]): sector, initial window angle and
    /// $\vert \langle e^{j\psi\_z} \rangle \vert\_{max}$. The IDW weights $d\_{ck}$ (eq. 11) need it.
    pub coarse: Narrowed,
    /// Window used for filtering: a directional $q \in [0, m)$, or
    /// $q\_\Omega = m$ ([`MaskList::omni`]).
    pub window: usize,
    /// $h\_{\hat q} = \vert \langle e^{j\psi\_z} \rangle \vert$ over [`window`](Self::window).
    pub magnitude: f64,
    /// Refined directional window $q^\*$ (IDW, eqs. 8–11), the candidate compared with $\Omega$.
    /// Equal to [`window`](Self::window) unless $\Omega$ won.
    pub refined: usize,
}

impl<const N: usize, const PP: usize> MaskList<N, PP> {
    /// Selection kernel for the centre at column `i`, row `j`, given its coarse result `n` and
    /// its directional window `q` (the refined $q^\*$).
    ///
    /// # Safety
    ///
    /// The $N \times N$ window centred at $(i, j)$ must lie inside `z`
    /// (see [`MaskList::fits`]).
    #[inline(always)]
    pub unsafe fn select_unchecked<S>(&self, z: &ArrayBase<S, Ix2>, i: usize, j: usize, n: Narrowed, q: usize) -> Selected
    where
        S: Data<Elem = Complex64>,
    {
        // SAFETY: forwarded from the caller.
        let sq: Complex64 = unsafe { self.sum_at_unchecked(q, z, i, j) };
        // $h_q^2 = \vert \Sigma_q \vert^2 / \vert S_1 \vert^2$; $h_\Omega^2$ was computed by `narrow_down`.
        let lq = self.len(q) as f64;
        let hq2 = sq.norm_sqr() / (lq * lq);
        let (window, h2) = if n.omni_h2 > hq2 { (self.omni(), n.omni_h2) } else { (q, hq2) };
        Selected { coarse: n, window, magnitude: h2.sqrt(), refined: q }
    }

    /// [`select_unchecked`](Self::select_unchecked) with the window checked to fit `z`.
    ///
    /// # Panics
    ///
    /// If the window centred at $(i, j)$ leaves `z`, or `q` $\ge m$.
    pub fn select<S: Data<Elem = Complex64>>(&self, z: &ArrayBase<S, Ix2>, i: usize, j: usize, n: Narrowed, q: usize) -> Selected {
        assert!(Self::fits(z.dim(), i, j), "window centred at ({i}, {j}) leaves the {:?} image", z.dim());
        assert!(q < self.num_windows(), "directional window {q} out of range");
        // SAFETY: both checked above.
        unsafe { self.select_unchecked(z, i, j, n, q) }
    }

    /// Checks shared by the whole-image versions: `coarse` and `refined` must be the interior
    /// map of `z` ($[r, c] \leftrightarrow (j, i) = (r + e, c + e)$), and the windows directional.
    fn check_map<S: Data<Elem = Complex64>>(&self, z: &ArrayBase<S, Ix2>, coarse: &Array2<Narrowed>, refined: &Array2<usize>) {
        let (rows, cols) = z.dim();
        assert_eq!(coarse.dim(), PreMask::<N, PP>::interior(rows, cols), "coarse map is not the interior of z");
        assert_eq!(refined.dim(), coarse.dim(), "refined map does not match the coarse map");
        assert!(refined.iter().all(|&q| q < self.num_windows()), "refined map holds an out-of-range window");
    }

    /// Sequential [`select`](Self::select) over a whole coarse map (shape
    /// $(R - 2e, C - 2e)$, element $[r, c]$ at centre $(j, i) = (r + e, c + e)$).
    pub fn select_all<S: Data<Elem = Complex64>>(&self, z: &ArrayBase<S, Ix2>, coarse: &Array2<Narrowed>, refined: &Array2<usize>) -> Array2<Selected> {
        self.select_all_cancellable(z, coarse, refined, &AtomicBool::new(false)).unwrap()
    }

    /// [`select_all`](Self::select_all) that stops with [`Cancelled`] once `cancel` is set
    /// (checked once per output row).
    pub fn select_all_cancellable<S: Data<Elem = Complex64>>(
        &self,
        z: &ArrayBase<S, Ix2>,
        coarse: &Array2<Narrowed>,
        refined: &Array2<usize>,
        cancel: &AtomicBool,
    ) -> Result<Array2<Selected>, Cancelled> {
        self.check_map(z, coarse, refined);
        let e = N / 2;
        let mut out = Vec::with_capacity(coarse.len());
        for (r, row) in coarse.outer_iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return Err(Cancelled);
            }
            for (c, (n, q)) in row.iter().zip(refined.row(r)).enumerate() {
                // SAFETY: $[r, c]$ is an interior centre of `z` (checked by `check_map`).
                out.push(unsafe { self.select_unchecked(z, c + e, r + e, *n, *q) });
            }
        }
        Ok(Array2::from_shape_vec(coarse.dim(), out).unwrap())
    }

    /// Parallel [`select_all`](Self::select_all) (rayon, one task per output row), bit-identical
    /// results: every centre runs the same kernel.
    pub fn select_par<S: Data<Elem = Complex64> + Sync>(&self, z: &ArrayBase<S, Ix2>, coarse: &Array2<Narrowed>, refined: &Array2<usize>) -> Array2<Selected> {
        self.select_par_cancellable(z, coarse, refined, &AtomicBool::new(false)).unwrap()
    }

    /// [`select_par`](Self::select_par) that stops with [`Cancelled`] once `cancel` is set
    /// (checked before every row; rows already running finish).
    pub fn select_par_cancellable<S: Data<Elem = Complex64> + Sync>(
        &self,
        z: &ArrayBase<S, Ix2>,
        coarse: &Array2<Narrowed>,
        refined: &Array2<usize>,
        cancel: &AtomicBool,
    ) -> Result<Array2<Selected>, Cancelled> {
        self.check_map(z, coarse, refined);
        let e = N / 2;
        let (out_r, out_c) = coarse.dim();
        let z: ArrayView2<Complex64> = z.view();
        let mut out = vec![Selected::default(); out_r * out_c];
        if out_c > 0 {
            out.par_chunks_mut(out_c).enumerate().try_for_each(|(r, dst)| {
                if cancel.load(Ordering::Relaxed) {
                    return Err(Cancelled);
                }
                for (c, ((d, n), q)) in dst.iter_mut().zip(coarse.row(r)).zip(refined.row(r)).enumerate() {
                    // SAFETY: $[r, c]$ is an interior centre of `z` (checked by `check_map`).
                    *d = unsafe { self.select_unchecked(&z, c + e, r + e, *n, *q) };
                }
                Ok(())
            })?;
        }
        Ok(Array2::from_shape_vec((out_r, out_c), out).unwrap())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mask_list;

    fn image(rows: usize, cols: usize, f: impl Fn(f64, f64) -> f64) -> Array2<Complex64> {
        Array2::from_shape_fn((rows, cols), |(y, x)| Complex64::from_polar(1.0, f(x as f64, y as f64)))
    }

    /// $\Omega$ is the $5 \times 5$ square and is reachable through the generic window API.
    #[test]
    fn omni_window() {
        let m = mask_list!(11, 3.0);
        assert_eq!(m.omni(), 20);
        let mut v = Vec::new();
        m.iter_win(m.omni(), |x, y| v.push((x, y)));
        let want: Vec<_> = (-2..=2).flat_map(|y| (-2..=2).map(move |x| (x, y))).collect();
        assert_eq!(v, want);
        assert_eq!(m.len(m.omni()), 25);
    }

    /// The refactored `mean_at` equals a direct mean over the window points, for every window
    /// (omni included), on real and complex images.
    #[test]
    fn mean_at_matches_direct() {
        let m = mask_list!(11, 3.0);
        let z = image(17, 19, |x, y| 0.3 * x * x - 0.2 * y + (x * y).sin());
        let psi = z.mapv(|v| v.arg());
        let (i, j) = (9, 7);
        for q in 0..=m.omni() {
            let (mut sz, mut sp, mut k) = (Complex64::new(0.0, 0.0), 0.0, 0);
            m.iter_win(q, |dx, dy| {
                let (px, py) = ((i as i32 + dx) as usize, (j as i32 + dy) as usize);
                sz += z[(py, px)];
                sp += psi[(py, px)];
                k += 1;
            });
            assert_eq!(k, m.len(q));
            assert!((m.mean_at(q, &z, i, j) - sz / k as f64).norm() < 1e-14);
            assert!((m.mean_at(q, &psi, i, j) - sp / k as f64).abs() < 1e-14);
        }
    }

    #[test]
    #[should_panic(expected = "leaves")]
    fn mean_at_checks_bounds_once() {
        let m = mask_list!(11, 3.0);
        let z = image(11, 11, |_, _| 0.0);
        let _: Complex64 = m.mean_at(0, &z, 4, 5);
    }

    /// Constant phase: every window has $h = 1$ (up to rounding), so either candidate is valid.
    #[test]
    fn flat_is_fully_homogeneous() {
        let m = mask_list!(11, 3.0);
        let z = image(15, 15, |_, _| 0.7);
        let coarse = m.pre.narrow_down_all(&z);
        for s in m.select_all(&z, &coarse, &m.refine_all(&coarse)) {
            assert!(s.window == s.refined || s.window == m.omni());
            assert!((s.magnitude - 1.0).abs() < 1e-12);
        }
    }

    /// Ramp $\psi = 0.5x$: fringes along $y$. The strip along $y$ ($q = 10$,
    /// $\theta = \frac{\pi}{2}$) spans 3 columns, $h = \frac{1 + 2\cos 0.5}{3} \approx 0.92$, and
    /// beats $\Omega$ (5 columns, $h \approx 0.77$). The cross-fringe strip ($q = 0$, 11 columns,
    /// $h \approx 0.14$) loses to $\Omega$.
    #[test]
    fn picks_more_homogeneous_window() {
        let m = mask_list!(11, 3.0);
        let z = image(15, 15, |x, _| 0.5 * x);
        let base = m.pre.narrow_down(&z, 7, 7); // carries $h_\Omega^2$
        assert_eq!(m.select(&z, 7, 7, base, 10).window, 10);
        assert_eq!(m.select(&z, 7, 7, base, 0).window, m.omni());
        let s = m.select(&z, 7, 7, base, 0);
        assert_eq!(s.refined, 0);
        assert!((s.magnitude - m.mean_at(m.omni(), &z, 7, 7).norm()).abs() < 1e-14);
    }

    /// Parallel equals sequential bit for bit; cancellation works.
    #[test]
    fn select_par_matches_sequential() {
        let m = mask_list!(11, 3.0);
        let m9 = mask_list!(9, 3.0);
        for (rows, cols) in [(11, 11), (37, 53), (64, 20), (5, 40)] {
            let z = image(rows, cols, |x, y| 0.9 * x - 0.4 * y + 0.03 * x * y + (7.0 * x * y).sin());
            let coarse = m.pre.narrow_down_all(&z);
            let refined = m.refine_all(&coarse);
            let seq = m.select_all(&z, &coarse, &refined);
            assert_eq!(m.select_par(&z, &coarse, &refined), seq);
            for ((r, c), s) in seq.indexed_iter() {
                assert_eq!(*s, m.select(&z, c + 5, r + 5, coarse[(r, c)], refined[(r, c)]));
            }
            let c9 = m9.pre.narrow_down_all(&z);
            let r9 = m9.refine_all(&c9);
            assert_eq!(m9.select_par(&z, &c9, &r9), m9.select_all(&z, &c9, &r9));
        }
        let z = image(30, 30, |_, _| 0.0);
        let coarse = m.pre.narrow_down_all(&z);
        let q0 = coarse.mapv(|n| n.window);
        let stop = AtomicBool::new(true);
        assert_eq!(m.select_all_cancellable(&z, &coarse, &q0, &stop), Err(Cancelled));
        assert_eq!(m.select_par_cancellable(&z, &coarse, &q0, &stop), Err(Cancelled));
    }
}
