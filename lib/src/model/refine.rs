//! IDW refinement of the window angle, (Lee et al., 2020), Sec. III, eqs. 8–11.
//!
//! The coarse step ([`coarse`](super::coarse)) gives every centre $k$ one of only 4 initial
//! directions $\gamma\_k$ (the sector-centre windows) and its homogeneity
//! $h\_k = \vert \langle e^{j\psi\_z} \rangle \vert\_{max}$. The refinement looks at the
//! $N \times N$ neighbourhood of the coarse map around each centre $c$ and interpolates a direction
//! that can be any of the $m = 2(N - 1)$ strips:
//!
//! $$w\_{ck} = \frac{c\_{ck}\\, d\_{ck}}{\sum\_k c\_{ck}\\, d\_{ck}}, \qquad
//!   c\_{ck} = \frac{1}{\sqrt{(c\_x - k\_x)^2 + (c\_y - k\_y)^2}}, \qquad
//!   d\_{ck} = \begin{cases} h\_k & h\_k > 0.3\\,\mathrm{Max}\_c \\\\ 0 & \text{otherwise} \end{cases}$$
//!
//! (eqs. 8, 10, 11), with $\mathrm{Max}\_c = \max\_k h\_k$ over the neighbourhood, centre included.
//! Strongly noisy neighbours ($h\_k \le 0.3\\,\mathrm{Max}\_c$) do not vote, and close, homogeneous
//! ones weigh most.
//!
//! # Doubled angle (deviation from the literal eq. 9)
//!
//! Eq. 9 averages $e^{j\gamma\_k}$. A window direction is only defined modulo $\pi$, so two nearly
//! identical directions $\gamma \approx 0$ and $\gamma \approx \pi$ would cancel and give the
//! perpendicular $\approx \frac{\pi}{2}$. The average is taken on the doubled angle, where
//! $\gamma$ and $\gamma + \pi$ coincide (the standard mean of axial data):
//!
//! $$E\_c = \sum\_k c\_{ck}\\, d\_{ck}\\, e^{j 2\gamma\_k}, \qquad
//!   \hat\gamma\_c = \tfrac12 \arg E\_c \in [0, \pi), \qquad
//!   q^\* = \operatorname{round}\\!\Big(\hat\gamma\_c \frac{m}{\pi}\Big) \bmod m.$$
//!
//! The normalisation of eq. 8 is dropped: a positive factor does not change $\arg E\_c$.
//!
//! # Literal eq. 9
//!
//! [`IdwAngle::Literal`] (the default of [`lee`](super::lee)) averages $e^{j\gamma\_k}$ as printed,
//! $\hat\gamma\_c = \arg E\_c$, and takes the window whose angle is closest on $[0, \pi)$ without
//! wrapping, $q^\* = \min(\operatorname{round}(\hat\gamma\_c m / \pi), m - 1)$ ([`window_of`]). With every
//! $\gamma\_s \in (0, \pi)$ and non-negative weights, $E\_c$ lies in the upper half-plane, so
//! $\hat\gamma\_c \in (0, \pi)$. A neighbourhood split between directions near $0$ and near $\pi$
//! then gives $\approx \frac{\pi}{2}$, the failure the doubled angle avoids. The mode is
//! [`WindowSet::idw_angle`]; [`WithIdw`](super::windows::WithIdw) overrides it.
//!
//! # Four accumulators
//!
//! $\gamma\_k$ takes only the 4 values $\gamma\_s$ of the preprocessing windows
//! ([`WindowSet::pre_angle`]), so
//!
//! $$E\_c = \sum\_{s=0}^{3} W\_s\\, e^{j2\gamma\_s}, \qquad W\_s = \sum\_{k:\ s\_k = s} c\_{ck}\\, d\_{ck}:$$
//!
//! the neighbourhood loop only adds real weights into 4 accumulators, with no trigonometry or
//! complex arithmetic per neighbour; $e^{jk\gamma\_s}$ ($k = 1$ literal, $2$ doubled) is computed
//! once per map. vieira uses $\gamma\_s = \theta\_{q\_0(s)}$ (the window angle itself), so a
//! neighbourhood that votes for one sector only reproduces its window $q\_0$ exactly; Lee's
//! $\gamma\_s = \frac{3\pi}{32} + s\frac{\pi}{4}$ fall between windows and round to the closest.
//!
//! # Centre, border and degenerate cases
//!
//! * **Centre:** $c\_{cc} = 1/0$ is undefined and the centre is the pixel being estimated, so it
//!   gets weight $0$ through [`idw_table`](super::vieira::cck::idw_table) ($T\_{r^2 = 0} = 0$), not through a
//!   test in the loop. It does count in $\mathrm{Max}\_c$, as in the paper.
//! * **Border:** at the border of the coarse map only the neighbours that exist are used (the
//!   loop bounds are clipped once per centre). The output keeps the shape of the coarse map;
//!   pad the input image beforehand to filter every pixel (see `pad_symmetric`).
//! * **No vote:** if $E\_c = 0$ (every weight is $0$, e.g. a map of zero magnitudes) the centre
//!   keeps its initial window $q\_0$. Weights that cancel exactly (opposite doubled angles with
//!   equal weight) leave the direction undefined; rounding then picks one.
//!
//! # $\mathrm{Max}\_c$ for the whole map
//!
//! [`max_map`] computes $\mathrm{Max}\_c$ for every centre as a separable sliding maximum (a row
//! pass, then a column pass, each over $2e + 1$ values clipped to the map). A maximum does not
//! round, so this is exact, and it costs $2(2e + 1)$ comparisons per centre instead of $N^2$.

use ndarray::{Array2, ArrayView2};
use num_complex::Complex64;
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};

use super::coarse::Narrowed;
use super::vieira::{MaskList, PRE_WINDOWS};
use super::windows::{IdwAngle, WindowSet};
use crate::Cancelled;

/// Fraction of the local maximum below which a neighbour does not vote (eq. 11).
pub const IDW_THRESHOLD: f64 = 0.3;

/// $\max$ of `src[i - e ..= i + e]` (clipped) for every `i`, written to `dst`.
#[inline]
fn sliding_max(src: impl Fn(usize) -> f64, len: usize, e: usize, dst: &mut [f64]) {
    for (i, d) in dst.iter_mut().enumerate().take(len) {
        let (a, b) = (i.saturating_sub(e), (i + e).min(len - 1));
        let mut m = f64::NEG_INFINITY;
        for k in a..=b {
            m = m.max(src(k));
        }
        *d = m;
    }
}

/// $\mathrm{Max}\_c = \max\_k h\_k$ over the $(2e + 1)^2$ neighbourhood of every centre of the coarse
/// map (valid neighbours only), as a separable sliding maximum. Exact.
pub fn max_map(coarse: ArrayView2<Narrowed>, e: usize) -> Array2<f64> {
    let (rows, cols) = coarse.dim();
    let mut tmp = Array2::<f64>::zeros((rows, cols));
    for (src, mut dst) in coarse.outer_iter().zip(tmp.outer_iter_mut()) {
        sliding_max(|k| src[k].magnitude, cols, e, dst.as_slice_mut().unwrap());
    }
    let mut out = Array2::<f64>::zeros((rows, cols));
    for c in 0..cols {
        let mut col = vec![0.0; rows];
        sliding_max(|k| tmp[(k, c)], rows, e, &mut col);
        for (r, v) in col.into_iter().enumerate() {
            out[(r, c)] = v;
        }
    }
    out
}

/// Parallel [`max_map`] (rayon, one row per task), bit-identical.
pub fn max_map_par(coarse: ArrayView2<Narrowed>, e: usize) -> Array2<f64> {
    let (rows, cols) = coarse.dim();
    if rows * cols == 0 {
        return Array2::zeros((rows, cols));
    }
    let mut tmp = vec![0.0; rows * cols];
    tmp.par_chunks_mut(cols).enumerate().for_each(|(r, dst)| {
        let src = coarse.row(r);
        sliding_max(|k| src[k].magnitude, cols, e, dst);
    });
    let mut out = vec![0.0; rows * cols];
    out.par_chunks_mut(cols).enumerate().for_each(|(r, dst)| {
        let (a, b) = (r.saturating_sub(e), (r + e).min(rows - 1));
        dst.fill(f64::NEG_INFINITY);
        for y in a..=b {
            for (d, v) in dst.iter_mut().zip(&tmp[y * cols..(y + 1) * cols]) {
                *d = d.max(*v);
            }
        }
    });
    Array2::from_shape_vec((rows, cols), out).unwrap()
}

/// $\hat\gamma\\, m / \pi \in [0, m)$ from the 4 sector weights: $E = \sum\_s W\_s e^{jk\gamma\_s}$
/// (`ph` $= e^{jk\gamma\_s}$), $\hat\gamma = \frac1k \arg E$ mapped to $[0, \pi)$; `None` if $E = 0$.
#[inline(always)]
fn direction_from(mode: IdwAngle, m: usize, w: &[f64; PRE_WINDOWS], ph: &[Complex64; PRE_WINDOWS]) -> Option<f64> {
    let mut sum = Complex64::new(0.0, 0.0);
    for s in 0..PRE_WINDOWS {
        sum += ph[s] * w[s];
    }
    if sum.norm_sqr() == 0.0 {
        return None;
    }
    // doubled: $\hat\gamma = \frac12 \arg E \in (-\frac{\pi}{2}, \frac{\pi}{2}]$; literal: $\arg E$
    // (in $[0, \pi]$ when every $\gamma_s \in [0, \pi)$); then mapped to $[0, \pi)$
    let mut g = match mode {
        IdwAngle::Doubled => 0.5 * sum.arg(),
        IdwAngle::Literal => sum.arg(),
    };
    if g < 0.0 {
        g += core::f64::consts::PI;
    }
    Some(g * m as f64 / core::f64::consts::PI)
}

/// Window index of a fractional direction $t = \hat\gamma\\, m / \pi$: doubled
/// $\operatorname{round}(t) \bmod m$ (the axis wraps); literal $\min(\operatorname{round}(t), m - 1)$
/// (the closest window angle on $[0, \pi)$, no wrap, as eq. 9 reads).
#[inline(always)]
pub fn window_of(mode: IdwAngle, t: f64, m: usize) -> usize {
    let q = t.round() as usize;
    match mode {
        IdwAngle::Doubled => q % m,
        IdwAngle::Literal => q.min(m - 1),
    }
}

/// Interpolated direction of the centre at row `r`, column `c` of the coarse map, as a
/// fractional window index $\hat\gamma\_c\\, m / \pi \in [0, m)$, given $\mathrm{Max}\_c$ = `max_c` and
/// the sector phasors `ph` $= e^{jk\gamma\_s}$ ([`WindowSet::sector_phasors`] of
/// [`WindowSet::idw_angle`]). `None` when no neighbour votes ($E\_c = 0$). The reference
/// kernel; see the [module docs](self).
///
/// # Panics
///
/// If `(r, c)` is outside `coarse`.
#[inline]
pub fn idw_direction<W: WindowSet>(w: &W, coarse: ArrayView2<Narrowed>, max_c: f64, ph: &[Complex64; PRE_WINDOWS], r: usize, c: usize) -> Option<f64> {
    let e = W::SIDE / 2;
    let (rows, cols) = coarse.dim();
    let thr = IDW_THRESHOLD * max_c;
    let mut ws = [0.0f64; PRE_WINDOWS];
    // Loop bounds clipped once: only the neighbours that exist (no per-point check).
    for y in r.saturating_sub(e)..=(r + e).min(rows - 1) {
        let dy = y as i32 - r as i32;
        let row = coarse.row(y);
        for x in c.saturating_sub(e)..=(c + e).min(cols - 1) {
            let n = row[x];
            // $d_{ck} = h_k$ if $h_k > 0.3\,\mathrm{Max}_c$; $c_{ck} = T_{idw}[r^2]$ ($0$ at the centre)
            let d = if n.magnitude > thr { n.magnitude } else { 0.0 };
            ws[n.sector] += w.idw(x as i32 - c as i32, dy) * d;
        }
    }
    direction_from(w.idw_angle(), W::NUM_WINDOWS, &ws, ph)
}

/// Refined window $q^\*$ of the centre at row `r`, column `c` ([`idw_direction`], then
/// [`window_of`]); the initial window $q\_0$ when no neighbour votes.
#[inline]
pub fn refine_at<W: WindowSet>(w: &W, coarse: ArrayView2<Narrowed>, max_c: f64, ph: &[Complex64; PRE_WINDOWS], r: usize, c: usize) -> usize {
    match idw_direction(w, coarse, max_c, ph, r, c) {
        Some(t) => window_of(w.idw_angle(), t, W::NUM_WINDOWS),
        None => coarse[(r, c)].window, // no vote: keep $q_0$
    }
}

/// $c\_{ck}$ for every offset of the $N \times N$ neighbourhood, row-major
/// ($[(\Delta y + e) N + \Delta x + e]$).
fn idw_kernel<W: WindowSet>(w: &W) -> Vec<f64> {
    let e = (W::SIDE / 2) as i32;
    (-e..=e).flat_map(|dy| (-e..=e).map(move |dx| (dx, dy))).map(|(dx, dy)| w.idw(dx, dy)).collect()
}

/// Fast whole-map kernel, bit-identical to [`refine_at`]: the same values added in the same
/// order, but read from a compact structure-of-arrays copy of the coarse map (`h`: magnitudes,
/// `s`: sectors as `u8`, 9 bytes per centre instead of the 32 of [`Narrowed`]), with the weights
/// of each neighbourhood row taken as one slice of the precomputed kernel, no bounds checks and
/// no data-dependent store in the inner loop.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn refine_soa<W: WindowSet>(mode: IdwAngle, h: &[f64], s: &[u8], cols: usize, rows: usize, kern: &[f64], max_c: f64, ph: &[Complex64; PRE_WINDOWS], r: usize, c: usize, q0: usize) -> usize {
    let (n, e) = (W::SIDE, W::SIDE / 2);
    let thr = IDW_THRESHOLD * max_c;
    let mut w = [0.0f64; PRE_WINDOWS];
    let (x0, x1) = (c.saturating_sub(e), (c + e).min(cols - 1));
    for y in r.saturating_sub(e)..=(r + e).min(rows - 1) {
        let kr = &kern[(y + e - r) * n + (x0 + e - c)..][..=x1 - x0];
        let (hr, sr) = (&h[y * cols + x0..=y * cols + x1], &s[y * cols + x0..=y * cols + x1]);
        // Four independent accumulators instead of `w[sk] += v`: a data-dependent index makes
        // every update wait for the previous store. Adding an exact $0.0$ to the other three
        // leaves them unchanged, so the sums (and their order) are identical.
        for ((&hk, &sk), &ck) in hr.iter().zip(sr).zip(kr) {
            let v = ck * if hk > thr { hk } else { 0.0 };
            w[0] += if sk == 0 { v } else { 0.0 };
            w[1] += if sk == 1 { v } else { 0.0 };
            w[2] += if sk == 2 { v } else { 0.0 };
            w[3] += if sk == 3 { v } else { 0.0 };
        }
    }
    match direction_from(mode, W::NUM_WINDOWS, &w, ph) {
        Some(t) => window_of(mode, t, W::NUM_WINDOWS),
        None => q0,
    }
}

/// [`refine_soa`] for the `L` consecutive interior centres $c, \dots, c + L - 1$ of row $r$ at once
/// (their whole neighbourhood on the map). The neighbour loop is the same for each of them; doing
/// them together gives $4L$ independent accumulator chains instead of 4, so the additions no
/// longer wait on each other. Each centre's sums keep their order: bit-identical.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn refine_soa_lanes<W: WindowSet, const L: usize>(mode: IdwAngle, h: &[f64], s: &[u8], cols: usize, kern: &[f64], max_c: &[f64], ph: &[Complex64; PRE_WINDOWS], r: usize, c: usize, q0: &[Narrowed], dst: &mut [usize]) {
    let (n, e) = (W::SIDE, W::SIDE / 2);
    let thr: [f64; L] = std::array::from_fn(|t| IDW_THRESHOLD * max_c[t]);
    let mut w = [[0.0f64; L]; PRE_WINDOWS];
    for dy in 0..n {
        let row = (r + dy - e) * cols + c - e;
        let (hr, sr, kr) = (&h[row..row + n + L - 1], &s[row..row + n + L - 1], &kern[dy * n..dy * n + n]);
        for (dx, &ck) in kr.iter().enumerate() {
            for t in 0..L {
                let (hk, sk) = (hr[dx + t], sr[dx + t]);
                let v = ck * if hk > thr[t] { hk } else { 0.0 };
                w[0][t] += if sk == 0 { v } else { 0.0 };
                w[1][t] += if sk == 1 { v } else { 0.0 };
                w[2][t] += if sk == 2 { v } else { 0.0 };
                w[3][t] += if sk == 3 { v } else { 0.0 };
            }
        }
    }
    for t in 0..L {
        let wt = [w[0][t], w[1][t], w[2][t], w[3][t]];
        dst[t] = match direction_from(mode, W::NUM_WINDOWS, &wt, ph) {
            Some(a) => window_of(mode, a, W::NUM_WINDOWS),
            None => q0[t].window,
        };
    }
}

/// One row of $q^\*$: interior centres [`LANES`] at a time ([`refine_soa_lanes`]), the rest
/// (clipped neighbourhoods, row ends) one by one ([`refine_soa`]).
#[allow(clippy::too_many_arguments)]
fn refine_row<W: WindowSet>(mode: IdwAngle, h: &[f64], s: &[u8], cols: usize, rows: usize, kern: &[f64], maxes: &Array2<f64>, ph: &[Complex64; PRE_WINDOWS], coarse: &ndarray::CowArray<Narrowed, ndarray::Ix2>, r: usize, dst: &mut [usize]) {
    let e = W::SIDE / 2;
    let (mr, cr) = (maxes.row(r), coarse.row(r));
    let (mr, cr) = (mr.as_slice().unwrap(), cr.as_slice().unwrap());
    let interior_row = r >= e && r + e < rows;
    let mut c = 0;
    while c < cols {
        if interior_row && c >= e && c + LANES - 1 + e < cols {
            refine_soa_lanes::<W, LANES>(mode, h, s, cols, kern, &mr[c..c + LANES], ph, r, c, &cr[c..c + LANES], &mut dst[c..c + LANES]);
            c += LANES;
        } else {
            dst[c] = refine_soa::<W>(mode, h, s, cols, rows, kern, mr[c], ph, r, c, cr[c].window);
            c += 1;
        }
    }
}

/// Centres per [`refine_soa_lanes`] call. Measured (2048², vieira 9×9, rayon, Apple M3 Pro):
/// 1: 84.6 ms, 2: 66.9, **3: 58.3**, 4: 76.9, 5: 76.7, 6: 77.4, 8: 77.7 (why 4 and more are
/// slower was not investigated; the best value may differ on other CPUs).
const LANES: usize = 3;

/// [`refine_at`] for every centre of the coarse map, sequential. Output $[r, c]$ is $q^\*$ of
/// coarse element $[r, c]$.
pub fn refine_all<W: WindowSet>(w: &W, coarse: &Array2<Narrowed>) -> Array2<usize> {
    refine_all_cancellable(w, coarse, &AtomicBool::new(false)).unwrap()
}

/// [`refine_all`] that stops with [`Cancelled`] once `cancel` is set (checked once per row).
pub fn refine_all_cancellable<W: WindowSet>(w: &W, coarse: &Array2<Narrowed>, cancel: &AtomicBool) -> Result<Array2<usize>, Cancelled> {
    let (rows, cols) = coarse.dim();
    let mode = w.idw_angle();
    let maxes = max_map(coarse.view(), W::SIDE / 2);
    let (ph, kern) = (w.sector_phasors(mode), idw_kernel(w));
    let coarse = &coarse.as_standard_layout(); // no copy: maps built by this crate are standard
    let (h, s): (Vec<f64>, Vec<u8>) = coarse.iter().map(|n| (n.magnitude, n.sector as u8)).unzip();
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        if cancel.load(Ordering::Relaxed) {
            return Err(Cancelled);
        }
        let start = out.len();
        out.resize(start + cols, 0);
        refine_row::<W>(mode, &h, &s, cols, rows, &kern, &maxes, &ph, coarse, r, &mut out[start..]);
    }
    Ok(Array2::from_shape_vec((rows, cols), out).unwrap())
}

/// Parallel [`refine_all`] (rayon, one row per task), bit-identical: every centre runs the same
/// kernel with the same summation order.
pub fn refine_par<W: WindowSet>(w: &W, coarse: &Array2<Narrowed>) -> Array2<usize> {
    refine_par_cancellable(w, coarse, &AtomicBool::new(false)).unwrap()
}

/// [`refine_par`] that stops with [`Cancelled`] once `cancel` is set (checked before every row;
/// rows already running finish).
pub fn refine_par_cancellable<W: WindowSet>(w: &W, coarse: &Array2<Narrowed>, cancel: &AtomicBool) -> Result<Array2<usize>, Cancelled> {
    let (rows, cols) = coarse.dim();
    let mode = w.idw_angle();
    let maxes = max_map_par(coarse.view(), W::SIDE / 2);
    let (ph, kern) = (w.sector_phasors(mode), idw_kernel(w));
    let coarse = &coarse.as_standard_layout(); // no copy: maps built by this crate are standard
    let (h, s): (Vec<f64>, Vec<u8>) = coarse.as_slice().unwrap().par_iter().map(|n| (n.magnitude, n.sector as u8)).unzip();
    let mut out = vec![0usize; rows * cols];
    if cols > 0 {
        out.par_chunks_mut(cols).enumerate().try_for_each(|(r, dst)| {
            if cancel.load(Ordering::Relaxed) {
                return Err(Cancelled);
            }
            refine_row::<W>(mode, &h, &s, cols, rows, &kern, &maxes, &ph, coarse, r, dst);
            Ok(())
        })?;
    }
    Ok(Array2::from_shape_vec((rows, cols), out).unwrap())
}

/// vieira's methods (kept API), all with the doubled angle.
impl<const N: usize, const PP: usize> MaskList<N, PP> {
    /// $e^{j2\gamma\_s}$ for the 4 sector-centre windows ($\gamma\_s = \theta\_{q\_0(s)}$).
    pub fn doubled_sector_phasors(&self) -> [Complex64; PRE_WINDOWS] {
        WindowSet::sector_phasors(self, IdwAngle::Doubled)
    }

    /// [`idw_direction`](super::refine::idw_direction) with the doubled sector phasors `e2`.
    #[inline]
    pub fn idw_direction(&self, coarse: ArrayView2<Narrowed>, max_c: f64, e2: &[Complex64; PRE_WINDOWS], r: usize, c: usize) -> Option<f64> {
        idw_direction(self, coarse, max_c, e2, r, c)
    }

    /// [`refine_at`](super::refine::refine_at) with the doubled sector phasors `e2`.
    #[inline]
    pub fn refine_at(&self, coarse: ArrayView2<Narrowed>, max_c: f64, e2: &[Complex64; PRE_WINDOWS], r: usize, c: usize) -> usize {
        refine_at(self, coarse, max_c, e2, r, c)
    }

    /// [`refine_all`](super::refine::refine_all).
    pub fn refine_all(&self, coarse: &Array2<Narrowed>) -> Array2<usize> {
        refine_all(self, coarse)
    }

    /// [`refine_all_cancellable`](super::refine::refine_all_cancellable).
    pub fn refine_all_cancellable(&self, coarse: &Array2<Narrowed>, cancel: &AtomicBool) -> Result<Array2<usize>, Cancelled> {
        refine_all_cancellable(self, coarse, cancel)
    }

    /// [`refine_par`](super::refine::refine_par).
    pub fn refine_par(&self, coarse: &Array2<Narrowed>) -> Array2<usize> {
        refine_par(self, coarse)
    }

    /// [`refine_par_cancellable`](super::refine::refine_par_cancellable).
    pub fn refine_par_cancellable(&self, coarse: &Array2<Narrowed>, cancel: &AtomicBool) -> Result<Array2<usize>, Cancelled> {
        refine_par_cancellable(self, coarse, cancel)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mask_list;
    use core::f64::consts::PI;

    type Mask11 = MaskList<11, { crate::model::vieira::PRE_POINTS_11X11 }>;
    fn m() -> &'static Mask11 {
        &crate::model::vieira::WINDOW11X11
    }

    /// Coarse map from a sector map and a magnitude map.
    fn map(rows: usize, cols: usize, f: impl Fn(usize, usize) -> (usize, f64)) -> Array2<Narrowed> {
        Array2::from_shape_fn((rows, cols), |(r, c)| {
            let (s, h) = f(r, c);
            Narrowed { sector: s, window: m().pre.sector_center_window(s), magnitude: h, omni_h2: 0.0 }
        })
    }

    /// Brute force straight from eqs. 8–11 (doubled angle): enumerates the valid neighbours,
    /// computes $\mathrm{Max}$, the weights and $E$ with `from_polar` per neighbour.
    fn brute(coarse: &Array2<Narrowed>, r: usize, c: usize) -> usize {
        let (rows, cols) = coarse.dim();
        let (e, mm) = (5i32, m().num_windows());
        let nb: Vec<(i32, i32, Narrowed)> = (-e..=e)
            .flat_map(|dy| (-e..=e).map(move |dx| (dx, dy)))
            .filter_map(|(dx, dy)| {
                let (y, x) = (r as i32 + dy, c as i32 + dx);
                (y >= 0 && x >= 0 && (y as usize) < rows && (x as usize) < cols).then(|| (dx, dy, coarse[(y as usize, x as usize)]))
            })
            .collect();
        let max = nb.iter().map(|t| t.2.magnitude).fold(f64::NEG_INFINITY, f64::max);
        let mut sum = Complex64::new(0.0, 0.0);
        for (dx, dy, n) in &nb {
            if (*dx, *dy) == (0, 0) || n.magnitude <= 0.3 * max {
                continue;
            }
            let cck = 1.0 / ((dx * dx + dy * dy) as f64).sqrt();
            sum += Complex64::from_polar(cck * n.magnitude, 2.0 * m().angle(n.window));
        }
        if sum.norm() < 1e-12 {
            return coarse[(r, c)].window;
        }
        let g = (0.5 * sum.arg()).rem_euclid(PI);
        ((g * mm as f64 / PI).round() as usize) % mm
    }

    /// Doubled-angle mean of two directions with weights $a, b$, as a window index.
    fn mean_window(ga: f64, a: f64, gb: f64, b: f64) -> usize {
        let s = Complex64::from_polar(a, 2.0 * ga) + Complex64::from_polar(b, 2.0 * gb);
        let g = (0.5 * s.arg()).rem_euclid(PI);
        ((g * 20.0 / PI).round() as usize) % 20
    }

    #[test]
    fn uniform_sector_keeps_its_window() {
        for s in 0..PRE_WINDOWS {
            let cm = map(15, 17, |_, _| (s, 0.8));
            assert!(m().refine_all(&cm).iter().all(|&q| q == m().pre.sector_center_window(s)), "sector {s}");
        }
    }

    /// The $0/\pi$ wrap: half the map votes $\gamma\_0 = 3\pi/20$, half $\gamma\_3 = 18\pi/20$, which
    /// is $-2\pi/20$ mod $\pi$. The doubled-angle mean is $\approx \pi/40$, i.e. window 0 or 1
    /// (near the horizontal), never $\approx m/2 = 10$ (the perpendicular) as eq. 9 taken
    /// literally would give.
    #[test]
    fn wrap_is_handled() {
        let cm = map(11, 11, |_, c| if c < 5 { (0, 0.9) } else { (3, 0.9) });
        let q = m().refine_at(cm.view(), 0.9, &m().doubled_sector_phasors(), 5, 5);
        assert!(q <= 1 || q == 19, "q* = {q}");
        let (g0, g3) = (m().angle(3), m().angle(18));
        // literal eq. 9 would point to ~ (g0 + g3) / 2 ~ pi/2
        assert!(((g0 + g3) / 2.0 - PI / 2.0).abs() < 0.2);
        assert_eq!(q, brute(&cm, 5, 5));
    }

    /// Two sectors in two halves of the neighbourhood with different magnitudes: the result is
    /// the analytic doubled-angle mean of the two directions with the two total weights.
    #[test]
    fn two_sector_mean() {
        let cm = map(11, 11, |r, _| if r < 5 { (1, 0.9) } else { (2, 0.5) });
        let q = m().refine_at(cm.view(), 0.9, &m().doubled_sector_phasors(), 5, 5);
        let (mut wa, mut wb) = (0.0, 0.0);
        for r in 0..11i32 {
            for c in 0..11i32 {
                let d = ((r - 5) * (r - 5) + (c - 5) * (c - 5)) as f64;
                if d == 0.0 { continue; }
                if r < 5 { wa += 0.9 / d.sqrt() } else { wb += 0.5 / d.sqrt() }
            }
        }
        assert_eq!(q, mean_window(m().angle(8), wa, m().angle(13), wb));
    }

    /// A neighbour with $h \le 0.3\\,\mathrm{Max}$ does not vote, whatever its direction; one just
    /// above the threshold does.
    #[test]
    fn threshold_excludes_noisy_pixels() {
        let base = |s_far: usize, h_far: f64| map(11, 11, move |r, c| if (r, c) == (0, 0) { (s_far, h_far) } else if r == 5 && c == 4 { (1, 1.0) } else { (0, 0.0) });
        let e2 = m().doubled_sector_phasors();
        // at exactly 0.3 Max: excluded -> only the sector-1 neighbour votes
        assert_eq!(m().refine_at(base(3, 0.3).view(), 1.0, &e2, 5, 5), m().pre.sector_center_window(1));
        // just above: it votes and moves the result
        let q = m().refine_at(base(3, 0.31).view(), 1.0, &e2, 5, 5);
        assert_eq!(q, brute(&base(3, 0.31), 5, 5));
    }

    /// The centre does not vote: changing its own sector (with $h$ below the max) does not change
    /// $q^\*$.
    #[test]
    fn centre_does_not_vote() {
        let with = |s| map(11, 11, move |r, c| if (r, c) == (5, 5) { (s, 0.7) } else if c < 5 { (1, 0.8) } else { (2, 0.6) });
        let e2 = m().doubled_sector_phasors();
        let qs: Vec<usize> = (0..PRE_WINDOWS).map(|s| m().refine_at(with(s).view(), 0.8, &e2, 5, 5)).collect();
        assert!(qs.iter().all(|&q| q == qs[0]), "{qs:?}");
    }

    /// $1/r$: a neighbour at distance 1 outweighs one of equal $h$ at distance 5.
    #[test]
    fn near_outweighs_far() {
        let cm = map(11, 11, |r, c| match (r, c) { (5, 6) => (1, 1.0), (0, 5) => (2, 1.0), _ => (0, 0.0) });
        let q = m().refine_at(cm.view(), 1.0, &m().doubled_sector_phasors(), 5, 5);
        assert_eq!(q, mean_window(m().angle(8), 1.0, m().angle(13), 0.2));
        assert!((q as i32 - 8).abs() < (q as i32 - 13).abs());
    }

    #[test]
    fn no_vote_keeps_initial_window() {
        let cm = map(9, 9, |r, _| (r % 4, 0.0));
        assert_eq!(m().refine_all(&cm), cm.mapv(|n| n.window));
    }

    /// Every centre, border and corners included, equals the brute-force definition on a
    /// random map, for both window sizes; parallel equals sequential bit for bit; the max map
    /// equals a brute-force max.
    #[test]
    fn matches_brute_force_everywhere() {
        let mut seed = 7u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let vals: Vec<(usize, f64)> = (0..23 * 31).map(|_| ((rnd() * 4.0) as usize, rnd())).collect();
        let cm = map(23, 31, |r, c| vals[r * 31 + c]);
        let q = m().refine_all(&cm);
        assert_eq!(m().refine_par(&cm), q);
        // the fast structure-of-arrays path equals the reference per-centre kernel bit for bit
        let (mx, e2) = (max_map(cm.view(), 5), m().doubled_sector_phasors());
        assert_eq!(q, Array2::from_shape_fn(cm.dim(), |(r, c)| m().refine_at(cm.view(), mx[(r, c)], &e2, r, c)));
        for ((r, c), &v) in q.indexed_iter() {
            assert_eq!(v, brute(&cm, r, c), "({r}, {c})");
        }
        let mx = max_map(cm.view(), 5);
        assert_eq!(max_map_par(cm.view(), 5), mx);
        for ((r, c), &v) in mx.indexed_iter() {
            let want = cm.slice(ndarray::s![r.saturating_sub(5)..(r + 6).min(23), c.saturating_sub(5)..(c + 6).min(31)])
                .iter().map(|n| n.magnitude).fold(f64::NEG_INFINITY, f64::max);
            assert_eq!(v, want);
        }
        let m9 = mask_list!(9, 3.0);
        let c9 = cm.mapv(|n| Narrowed { window: m9.pre.sector_center_window(n.sector), ..n });
        assert_eq!(m9.refine_par(&c9), m9.refine_all(&c9));
        let (mx9, e9) = (max_map(c9.view(), 4), m9.doubled_sector_phasors());
        assert_eq!(m9.refine_all(&c9), Array2::from_shape_fn(c9.dim(), |(r, c)| m9.refine_at(c9.view(), mx9[(r, c)], &e9, r, c)));
    }

    #[test]
    fn empty_and_cancel() {
        let cm = map(0, 7, |_, _| (0, 0.0));
        assert_eq!(m().refine_all(&cm).dim(), (0, 7));
        assert_eq!(m().refine_par(&cm).dim(), (0, 7));
        let cm = map(5, 5, |_, _| (0, 1.0));
        let stop = AtomicBool::new(true);
        assert_eq!(m().refine_all_cancellable(&cm, &stop), Err(Cancelled));
        assert_eq!(m().refine_par_cancellable(&cm, &stop), Err(Cancelled));
    }
}
