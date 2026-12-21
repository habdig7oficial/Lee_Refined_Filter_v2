//! Sigma-range pixel selection and MMSE estimate of the filtered phase (Lee et al., 2020,
//! Sec. III-B and II-C, eqs. 3–7), with the local unwrapping of Lee et al. (1998, Sec. IV-A).
//!
//! For every centre $c$ the previous stages give the chosen window $\hat q$ ([`Selected::window`]:
//! a directional window or $\Omega$) and its homogeneity $h\_{\hat q}$; Step 3
//! ([`revise`](super::lee::revise)) gives the revised centre $\tilde\psi\_c$. This stage then:
//!
//! 1. **Noise statistics.** $(\psi\_\xi, \sigma\_v^2)$ = [`NoiseStats::stats`]$(\vert\rho\_c\vert)$,
//!    with $\vert\rho\_c\vert$ read from a coherence raster when one is given, otherwise the local
//!    estimate $h\_{\hat q} = \vert\langle e^{j\psi} \rangle\vert$ of the chosen window.
//! 2. **Local unwrapping** around an anchor $a$: $d\_k = \operatorname{wrap}(\psi\_k - a)$. Lee 1998
//!    (Sec. IV-A), whose eqs. 6–7 Lee 2020 reuses, takes the phase of the complex average of the
//!    centre $3 \times 3$ pixels,
//!    $$\varphi\_0 = \arg \sum\_{\vert\Delta x\vert, \vert\Delta y\vert \le 1} e^{j\psi\_{c + \Delta}},$$
//!    which is far less noisy than the centre pixel itself.
//! 3. **Sigma range (eq. 3)** around a range centre $r$ (unwrapped as $\delta = \operatorname{wrap}(r - a)$):
//!    pixel $k$ is kept iff
//!    $$\delta - \psi\_\xi < d\_k \le \delta + \psi\_\xi,$$
//!    i.e. $r - \psi\_\xi < \psi\_k \le r + \psi\_\xi$ as printed.
//! 4. **Local statistics** of the $n$ kept pixels, in one pass:
//!    $$\bar d = \frac1n \sum\_k d\_k, \qquad \mathrm{var} = \frac1n \sum\_k d\_k^2 - \bar d^2$$
//!    (the population variance, as in the local-statistics filters of Lee 1980 / 2009).
//! 5. **MMSE (eqs. 6–7).**
//!    $$b = \max\left(0,\ \frac{\mathrm{var} - \sigma\_v^2}{\mathrm{var}}\right), \qquad
//!      \hat\psi\_x = \operatorname{wrap}\left(\bar\psi\_z + b\,(\psi\_z - \bar\psi\_z)\right),$$
//!    with $\psi\_z$ unwrapped around the local mean $\bar\psi\_z$. The result is in $(-\pi, \pi]$.
//!
//! # Variants ([`MmseVariant`])
//!
//! The papers leave the anchor, the range centre and the plane of the mean open or spread over
//! two papers; four combinations are implemented:
//!
//! | variant | anchor $a$ | range centre $r$ | local mean $\bar\psi\_z$ |
//! |---|---|---|---|
//! | [`Centre`](MmseVariant::Centre) | $\tilde\psi\_c$ | $\tilde\psi\_c$ | $a + \bar d$ |
//! | [`Literal`](MmseVariant::Literal) | $\varphi\_0$ | $\tilde\psi\_c$ (Lee 2020 as printed) | $a + \bar d$ |
//! | [`Anchor`](MmseVariant::Anchor) | $\varphi\_0$ | $\varphi\_0$ | $a + \bar d$ |
//! | [`Complex`](MmseVariant::Complex) (default) | $\varphi\_0$ | $\varphi\_0$ | $\arg \sum\_{k\ \text{kept}} e^{j\psi\_k}$ |
//!
//! [`Complex`](MmseVariant::Complex) is Lee 1998's complex-plane path: the mean is the phase of
//! the phasor sum of the kept pixels and only the weight $b$ uses the unwrapped phases. Unwrapping
//! around a noisy point drags $\bar d$ towards that point's noise, so the anchor and the range
//! centre matter most at low coherence (see `filter_validation.md`). With $r = \varphi\_0$ the
//! revised centre $\tilde\psi\_c$ is not used, unless eq. 6 is given it ([`CentreValue::Revised`]).
//!
//! # Which centre phase eq. 6 filters
//!
//! Eq. 6 is written with $\psi\_z$, the same subscript as $\bar\psi\_z$ and $\mathrm{var}(\psi\_z)$:
//! the observed phase. This is also Lee 2009 (Step 3 of the improved sigma filter: "the center
//! pixel is then filtered by applying (6)"). [`CentreValue::Observed`] follows this;
//! [`CentreValue::Revised`] (default) puts $\tilde\psi\_c$ into eq. 6 instead (what the R
//! reference does). The validation measured a lower error with the revised value in every case
//! (e.g. 7.6° → 6.0° at $L = 4$, $\vert\rho\vert = 0.7$) and the same residues, so it is the default.
//!
//! # Edge cases
//!
//! * **$\mathrm{var} = 0$** (all kept phases equal): $b = 0$, $\hat\psi\_x = \bar\psi\_z$.
//! * **$n = 0$** (nothing in the range): $\hat\psi\_x = r$, $b = 0$.
//! * **Phasor sum $0$** ([`Complex`](MmseVariant::Complex), kept phasors cancel exactly): the
//!   linear mean $a + \bar d$ is used.
//! * $b \le 1$ always, since $\sigma\_v^2 \ge 0$.
//!
//! # Cost
//!
//! One pass over the $\vert S\_{\hat q} \vert \le 49$ points of the window, branch-free: the
//! range test becomes a $0/1$ factor on the accumulators, so the loop does not depend on the
//! data. $\varphi\_0$ reads 9 precomputed phasors; one table lookup per centre for
//! $(\psi\_\xi, \sigma\_v^2)$.

use core::f64::consts::PI;
use ndarray::{Array2, ArrayView2};
use num_complex::Complex64;
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};

use super::lee::revise::wrap;
use super::select::Selected;
use super::windows::WindowSet;
use crate::noise::NoiseStats;
use crate::Cancelled;

/// Which centre phase eq. 6 filters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CentreValue {
    /// The observed $\psi\_z$ (Lee 2020's notation, Lee 2009).
    Observed,
    /// The revised $\tilde\psi\_c$ (the R reference). Default: lower error in every case of
    /// `filter_validation.md`, for one $3 \times 3$ revision pass.
    #[default]
    Revised,
}

/// Anchor, sigma-range centre and plane of the local mean (see the [module docs](self)).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MmseVariant {
    /// Unwrap and range around the revised centre $\tilde\psi\_c$, linear mean.
    Centre,
    /// Unwrap around $\varphi\_0$ (Lee 1998), range around $\tilde\psi\_c$ (Lee 2020 as printed), linear mean.
    Literal,
    /// Unwrap and range around $\varphi\_0$, linear mean.
    Anchor,
    /// Unwrap and range around $\varphi\_0$, mean = phase of the phasor sum (Lee 1998's complex plane). Default.
    #[default]
    Complex,
}

impl MmseVariant {
    /// Whether the revised centre $\tilde\psi\_c$ enters the computation (as anchor or range centre).
    pub const fn uses_revised_centre(self) -> bool {
        matches!(self, Self::Centre | Self::Literal)
    }
}

/// Output of the MMSE stage for one centre.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Filtered {
    /// $\hat\psi\_x \in (-\pi, \pi]$.
    pub phase: f64,
    /// MMSE weight $b \in [0, 1]$: $0$ returns the local mean, $1$ the centre unchanged.
    pub b: f64,
    /// $\vert\rho\_c\vert$ used for the noise statistics (raster value or $h\_{\hat q}$).
    pub rho: f64,
    /// $n$: window pixels inside the sigma range.
    pub count: u32,
    /// Strip width $w$ the MMSE averaged over when the window set has a
    /// [`StripRule`](super::windows::StripRule) (adaptive or fixed); $0$ when it used $\Omega$ or the
    /// selection's own window.
    pub width: f64,
}

/// $\operatorname{wrap}$ into $(-\pi, \pi]$ (the phase convention of `arg`).
#[inline(always)]
fn wrap_half_open(x: f64) -> f64 {
    let w = wrap(x);
    if w <= -PI { w + 2.0 * PI } else { w }
}

/// $\varphi\_0 = \arg$ of the sum of the $3 \times 3$ phasors around $(i, j)$.
///
/// # Safety
///
/// $(i \pm 1, j \pm 1)$ must lie inside `u`.
#[inline(always)]
pub unsafe fn anchor3(u: &ArrayView2<Complex64>, i: usize, j: usize) -> f64 {
    let mut s = Complex64::new(0.0, 0.0);
    for y in j - 1..=j + 1 {
        for x in i - 1..=i + 1 {
            // SAFETY: forwarded from the caller.
            s += unsafe { *u.uget((y, x)) };
        }
    }
    s.im.atan2(s.re)
}

/// The MMSE estimate for window `q` centred at column `i`, row `j`: `psi` the observed phases,
/// `u` $= e^{j\psi}$ (same shape), `reference` $= \tilde\psi\_c$, `centre` the value eq. 6 filters
/// ([`CentreValue`]), `rho` $= \vert\rho\_c\vert$ and the noise statistics. `strip`: candidate
/// width index of the window set's [`StripRule`](super::windows::StripRule) for a directional
/// window ([`WindowSet::iter_strip`]); `None` averages window `q` itself.
///
/// # Safety
///
/// The $N \times N$ neighbourhood centred at $(i, j)$ must lie inside `psi` and `u`
/// ([`WindowSet::fits`]), and $N \ge 3$.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn mmse_unchecked<W: WindowSet>(
    w: &W,
    psi: &ArrayView2<f64>,
    u: &ArrayView2<Complex64>,
    i: usize,
    j: usize,
    q: usize,
    strip: Option<usize>,
    reference: f64,
    centre: f64,
    rho: f64,
    stats: (f64, f64),
    variant: MmseVariant,
) -> Filtered {
    debug_assert!(W::fits(psi.dim(), i, j) && psi.dim() == u.dim(), "window centred at ({i}, {j}) leaves the image");
    let strip = strip.filter(|_| q < W::NUM_WINDOWS);
    // SAFETY (all calls): forwarded from the caller.
    let mut f = match variant {
        MmseVariant::Centre => unsafe { kernel::<W, false>(w, psi, u, i, j, q, strip, reference, reference, centre, rho, stats) },
        MmseVariant::Literal => unsafe { kernel::<W, false>(w, psi, u, i, j, q, strip, anchor3(u, i, j), reference, centre, rho, stats) },
        MmseVariant::Anchor => unsafe {
            let a = anchor3(u, i, j);
            kernel::<W, false>(w, psi, u, i, j, q, strip, a, a, centre, rho, stats)
        },
        MmseVariant::Complex => unsafe {
            let a = anchor3(u, i, j);
            kernel::<W, true>(w, psi, u, i, j, q, strip, a, a, centre, rho, stats)
        },
    };
    if let (Some(wi), Some(rule)) = (strip, w.strip_rule()) {
        f.width = rule.widths[wi];
    }
    f
}

/// The loop shared by every variant: anchor `a`, range centre `r`; `COMPLEX` adds the phasor sum.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn kernel<W: WindowSet, const COMPLEX: bool>(
    w: &W,
    psi: &ArrayView2<f64>,
    u: &ArrayView2<Complex64>,
    i: usize,
    j: usize,
    q: usize,
    strip: Option<usize>,
    a: f64,
    r: f64,
    centre: f64,
    rho: f64,
    (psi_xi, sigma_v2): (f64, f64),
) -> Filtered {
    let delta = wrap(r - a);
    let (lo, hi) = (delta - psi_xi, delta + psi_xi);
    let (mut n, mut s, mut s2) = (0.0f64, 0.0f64, 0.0f64);
    let mut cs = Complex64::new(0.0, 0.0);
    let body = |dx: i32, dy: i32| {
        let (px, py) = (i.wrapping_add_signed(dx as isize), j.wrapping_add_signed(dy as isize));
        // SAFETY: $\vert \Delta x \vert, \vert \Delta y \vert \le e$ and the caller guarantees the fit.
        let d = wrap(unsafe { *psi.uget((py, px)) } - a);
        let keep = ((d > lo) & (d <= hi)) as u8 as f64;
        n += keep;
        s += keep * d;
        s2 += keep * d * d;
        if COMPLEX {
            // SAFETY: as above.
            cs += unsafe { *u.uget((py, px)) } * keep;
        }
    };
    match strip {
        Some(wi) => w.iter_strip(wi, q, body),
        None => w.iter_win(q, body),
    }
    if n == 0.0 {
        return Filtered { phase: wrap_half_open(r), b: 0.0, rho, count: 0, width: 0.0 };
    }
    let mean = s / n;
    let var = (s2 / n - mean * mean).max(0.0);
    let b = if var > 0.0 { ((var - sigma_v2) / var).max(0.0) } else { 0.0 };
    let m = if COMPLEX && cs.norm_sqr() > 0.0 { cs.im.atan2(cs.re) } else { a + mean };
    Filtered { phase: wrap_half_open(m + b * wrap(centre - m)), b, rho, count: n as u32, width: 0.0 }
}

/// Linear element offsets $\Delta y\, s\_0 + \Delta x\, s\_1$ of every window the MMSE stage
/// can average, for one pair of strides $(s\_0, s\_1)$ shared by `psi` and `u`, in the visiting
/// order of [`WindowSet::iter_strip`] / [`WindowSet::iter_win`]. Window $(w\_i, q)$, $q \le m$
/// ($q = m$: $\Omega$), is `offs[start[k]..start[k + 1]]` with $k = w\_i (m + 1) + q$.
///
/// Built once per image, it replaces the per-point reconstruction of the strip (symmetry
/// transform, `i8` to `i32`, two stride multiplications) by one load: same points, same order,
/// so the sums are bit-identical.
struct Offsets {
    offs: Vec<isize>,
    start: Vec<usize>,
    m: usize,
}

impl Offsets {
    fn new<W: WindowSet>(w: &W, s0: isize, s1: isize) -> Self {
        let m = W::NUM_WINDOWS;
        let n_w = w.strip_rule().map_or(1, |r| r.widths.len());
        let (mut offs, mut start) = (Vec::new(), vec![0]);
        for wi in 0..n_w {
            for q in 0..=m {
                let mut f = |dx: i32, dy: i32| offs.push(dy as isize * s0 + dx as isize * s1);
                match w.strip_rule() {
                    Some(_) if q < m => w.iter_strip(wi, q, &mut f),
                    _ => w.iter_win(q, &mut f),
                }
                start.push(offs.len());
            }
        }
        Self { offs, start, m }
    }

    #[inline(always)]
    fn window(&self, strip: Option<usize>, q: usize) -> &[isize] {
        let k = strip.unwrap_or(0) * (self.m + 1) + q;
        &self.offs[self.start[k]..self.start[k + 1]]
    }
}

/// [`kernel`] over precomputed offsets ([`Offsets`]) from the centre's element pointers.
///
/// # Safety
///
/// Every `pc.offset(o)` / `uc.offset(o)` must stay inside its array.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn kernel_offs<const COMPLEX: bool>(pc: *const f64, uc: *const Complex64, offs: &[isize], a: f64, r: f64, centre: f64, rho: f64, (psi_xi, sigma_v2): (f64, f64)) -> Filtered {
    let delta = wrap(r - a);
    let (lo, hi) = (delta - psi_xi, delta + psi_xi);
    let (mut n, mut s, mut s2) = (0.0f64, 0.0f64, 0.0f64);
    let mut cs = Complex64::new(0.0, 0.0);
    for &o in offs {
        // SAFETY: forwarded from the caller.
        let d = wrap(unsafe { *pc.offset(o) } - a);
        let keep = ((d > lo) & (d <= hi)) as u8 as f64;
        n += keep;
        s += keep * d;
        s2 += keep * d * d;
        if COMPLEX {
            // SAFETY: as above.
            cs += unsafe { *uc.offset(o) } * keep;
        }
    }
    if n == 0.0 {
        return Filtered { phase: wrap_half_open(r), b: 0.0, rho, count: 0, width: 0.0 };
    }
    let mean = s / n;
    let var = (s2 / n - mean * mean).max(0.0);
    let b = if var > 0.0 { ((var - sigma_v2) / var).max(0.0) } else { 0.0 };
    let m = if COMPLEX && cs.norm_sqr() > 0.0 { cs.im.atan2(cs.re) } else { a + mean };
    Filtered { phase: wrap_half_open(m + b * wrap(centre - m)), b, rho, count: n as u32, width: 0.0 }
}

/// Checks the inputs of [`mmse_all`] / [`mmse_par`] and returns the margin $r$ of `reference`.
fn check(rows: usize, cols: usize, e: usize, u: &ArrayView2<Complex64>, reference: &ArrayView2<f64>, selected: &Array2<Selected>, coherence: Option<&ArrayView2<f64>>) -> usize {
    assert!(e >= 1, "windows must be at least 3x3");
    assert_eq!(u.dim(), (rows, cols), "phasors must have the shape of psi");
    let (rr, rc) = reference.dim();
    assert!(rr <= rows && rc <= cols && rows - rr == cols - rc && (rows - rr) % 2 == 0, "reference map is not a centred interior of psi");
    let r = (rows - rr) / 2;
    assert!(r <= e, "reference margin {r} exceeds the window margin {e}");
    assert_eq!(selected.dim(), (rows.saturating_sub(2 * e), cols.saturating_sub(2 * e)), "selection map is not the interior of psi");
    if let Some(c) = coherence {
        assert_eq!(c.dim(), (rows, cols), "coherence raster must have the shape of psi");
    }
    r
}

/// The inputs of the MMSE stage over a whole image (see [`mmse_all`]).
#[derive(Clone, Copy)]
pub struct MmseInput<'a> {
    /// Observed phase $\psi\_z$, shape $(R, C)$.
    pub psi: ArrayView2<'a, f64>,
    /// $e^{j\psi\_z}$, shape $(R, C)$.
    pub phasors: ArrayView2<'a, Complex64>,
    /// Revised centres $\tilde\psi\_c$, shape $(R - 2r, C - 2r)$ with $r \le e$, or `psi` ($r = 0$).
    pub reference: ArrayView2<'a, f64>,
    /// Optional $\vert\rho\vert$ raster, shape $(R, C)$; `None` uses $h\_{\hat q}$.
    pub coherence: Option<ArrayView2<'a, f64>>,
}

/// One output row (`a`) of the MMSE stage.
#[inline]
#[allow(clippy::too_many_arguments)]
fn row<W: WindowSet>(w: &W, inp: &MmseInput, r: usize, selected: &Array2<Selected>, fringe: Option<&Array2<f64>>, offs: Option<&Offsets>, noise: &NoiseStats, centre: CentreValue, variant: MmseVariant, a: usize, dst: &mut [Filtered]) {
    let e = W::SIDE / 2;
    let (ps0, ps1) = (inp.psi.strides()[0], inp.psi.strides()[1]);
    let j = a + e;
    for (b, (d, s)) in dst.iter_mut().zip(selected.row(a)).enumerate() {
        let i = b + e;
        let reference = inp.reference[(j - r, i - r)];
        let c = match centre {
            CentreValue::Observed => inp.psi[(j, i)],
            CentreValue::Revised => reference,
        };
        let rho = inp.coherence.as_ref().map_or(s.magnitude, |c| c[(j, i)]);
        let stats = noise.stats(rho);
        let strip = w.strip_rule().map(|rule| rule.pick(stats.0, fringe.map_or(0.0, |k| k[(a, b)])));
        *d = match offs {
            Some(o) => {
                let q = s.window;
                let strip = strip.filter(|_| q < W::NUM_WINDOWS);
                let win = o.window(strip, q);
                // SAFETY: $(i, j)$ is an interior centre (`check`), so its window fits, and $e \ge 1$;
                // the offsets are those of the window's points for these strides.
                let (pc, uc) = unsafe { (inp.psi.as_ptr().offset(j as isize * ps0 + i as isize * ps1), inp.phasors.as_ptr().offset(j as isize * ps0 + i as isize * ps1)) };
                let mut f = unsafe {
                    match variant {
                        MmseVariant::Centre => kernel_offs::<false>(pc, uc, win, reference, reference, c, rho, stats),
                        MmseVariant::Literal => kernel_offs::<false>(pc, uc, win, anchor3(&inp.phasors, i, j), reference, c, rho, stats),
                        MmseVariant::Anchor => {
                            let an = anchor3(&inp.phasors, i, j);
                            kernel_offs::<false>(pc, uc, win, an, an, c, rho, stats)
                        }
                        MmseVariant::Complex => {
                            let an = anchor3(&inp.phasors, i, j);
                            kernel_offs::<true>(pc, uc, win, an, an, c, rho, stats)
                        }
                    }
                };
                if let (Some(wi), Some(rule)) = (strip, w.strip_rule()) {
                    f.width = rule.widths[wi];
                }
                f
            }
            // SAFETY: $(i, j)$ is an interior centre (`check`), so its window fits, and $e \ge 1$.
            None => unsafe { mmse_unchecked(w, &inp.psi, &inp.phasors, i, j, s.window, strip, reference, c, rho, stats, variant) },
        };
    }
}

/// [`Offsets`] when `psi` and `u` share their strides (always for arrays built by this crate).
fn offsets<W: WindowSet>(w: &W, inp: &MmseInput) -> Option<Offsets> {
    (inp.psi.strides() == inp.phasors.strides()).then(|| Offsets::new(w, inp.psi.strides()[0], inp.psi.strides()[1]))
}

/// The fringe-rate map $\hat k$ ([`fringe_map`](super::fringe::fringe_map)) when the window set's
/// strip rule reads it, else `None` (no cost).
fn fringe_for<W: WindowSet>(w: &W, inp: &MmseInput, parallel: bool, cancel: &AtomicBool) -> Result<Option<Array2<f64>>, Cancelled> {
    match w.strip_rule() {
        Some(rule) if rule.uses_fringe_rate() => super::fringe::fringe_map(&inp.phasors, W::SIDE / 2, parallel, cancel).map(Some),
        _ => Ok(None),
    }
}

/// Sequential MMSE stage over the whole image.
///
/// `selected` is the window selection ([`select`](super::select)), shape $(R - 2e, C - 2e)$.
/// Returns the same shape, element $[a, b]$ at centre $(j, i) = (a + e, b + e)$.
///
/// # Panics
///
/// If the shapes do not match ([`MmseInput`]) or $N < 3$.
pub fn mmse_all<W: WindowSet>(w: &W, inp: MmseInput, selected: &Array2<Selected>, noise: &NoiseStats, centre: CentreValue, variant: MmseVariant) -> Array2<Filtered> {
    mmse_all_cancellable(w, inp, selected, noise, centre, variant, &AtomicBool::new(false)).unwrap()
}

/// [`mmse_all`] that stops with [`Cancelled`] once `cancel` is set (checked once per row).
pub fn mmse_all_cancellable<W: WindowSet>(
    w: &W,
    inp: MmseInput,
    selected: &Array2<Selected>,
    noise: &NoiseStats,
    centre: CentreValue,
    variant: MmseVariant,
    cancel: &AtomicBool,
) -> Result<Array2<Filtered>, Cancelled> {
    let (rows, cols) = inp.psi.dim();
    let r = check(rows, cols, W::SIDE / 2, &inp.phasors, &inp.reference, selected, inp.coherence.as_ref());
    let (out_r, out_c) = selected.dim();
    let fringe = fringe_for(w, &inp, false, cancel)?;
    let offs = offsets(w, &inp);
    let mut out = vec![Filtered::default(); out_r * out_c];
    if out_c > 0 {
        for (a, dst) in out.chunks_mut(out_c).enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return Err(Cancelled);
            }
            row(w, &inp, r, selected, fringe.as_ref(), offs.as_ref(), noise, centre, variant, a, dst);
        }
    }
    Ok(Array2::from_shape_vec((out_r, out_c), out).unwrap())
}

/// Parallel [`mmse_all`] (rayon, one task per output row), bit-identical results.
pub fn mmse_par<W: WindowSet>(w: &W, inp: MmseInput, selected: &Array2<Selected>, noise: &NoiseStats, centre: CentreValue, variant: MmseVariant) -> Array2<Filtered> {
    mmse_par_cancellable(w, inp, selected, noise, centre, variant, &AtomicBool::new(false)).unwrap()
}

/// [`mmse_par`] that stops with [`Cancelled`] once `cancel` is set (checked before every row).
pub fn mmse_par_cancellable<W: WindowSet>(
    w: &W,
    inp: MmseInput,
    selected: &Array2<Selected>,
    noise: &NoiseStats,
    centre: CentreValue,
    variant: MmseVariant,
    cancel: &AtomicBool,
) -> Result<Array2<Filtered>, Cancelled> {
    let (rows, cols) = inp.psi.dim();
    let r = check(rows, cols, W::SIDE / 2, &inp.phasors, &inp.reference, selected, inp.coherence.as_ref());
    let (out_r, out_c) = selected.dim();
    let fringe = fringe_for(w, &inp, true, cancel)?;
    let offs = offsets(w, &inp);
    let mut out = vec![Filtered::default(); out_r * out_c];
    if out_c > 0 {
        out.par_chunks_mut(out_c).enumerate().try_for_each(|(a, dst)| {
            if cancel.load(Ordering::Relaxed) {
                return Err(Cancelled);
            }
            row(w, &inp, r, selected, fringe.as_ref(), offs.as_ref(), noise, centre, variant, a, dst);
            Ok(())
        })?;
    }
    Ok(Array2::from_shape_vec((out_r, out_c), out).unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::lee::LEE2020;
    use crate::model::vieira::WINDOW11X11;
    use crate::noise::NoiseConfig;
    use ndarray::Array2;

    const VARIANTS: [MmseVariant; 4] = [MmseVariant::Centre, MmseVariant::Literal, MmseVariant::Anchor, MmseVariant::Complex];

    /// A deterministic pseudo-random sequence in $[0, 1)$.
    fn lcg(seed: u64) -> impl FnMut() -> f64 {
        let mut s = seed;
        move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    fn phasors(psi: &Array2<f64>) -> Array2<Complex64> {
        psi.mapv(|p| Complex64::from_polar(1.0, p))
    }

    /// Window $\Omega$ (5×5) of vieira 11×11, centred in an 11×11 image.
    fn omni(psi: &Array2<f64>, reference: f64, centre: f64, stats: (f64, f64), v: MmseVariant) -> Filtered {
        let w = &*WINDOW11X11;
        let u = phasors(psi);
        unsafe { mmse_unchecked(w, &psi.view(), &u.view(), 5, 5, w.omni(), None, reference, centre, 0.5, stats, v) }
    }

    fn omni_points(psi: &Array2<f64>) -> Vec<f64> {
        (3..8).flat_map(|y| (3..8).map(move |x| (y, x))).map(|p| psi[p]).collect()
    }

    #[test]
    fn constant_image_is_unchanged_by_every_variant() {
        let psi = Array2::from_elem((11, 11), 1.25);
        for v in VARIANTS {
            let f = omni(&psi, 1.25, 1.25, (1.0, 0.3), v);
            assert!((f.phase - 1.25).abs() < 1e-15, "{v:?}: {}", f.phase);
            assert_eq!((f.b, f.count), (0.0, 25));
        }
    }

    #[test]
    fn anchor_is_the_phase_of_the_3x3_phasor_sum() {
        let mut rnd = lcg(1);
        let psi = Array2::from_shape_fn((11, 11), |_| PI * (2.0 * rnd() - 1.0));
        let u = phasors(&psi);
        let s: Complex64 = (4..7).flat_map(|y| (4..7).map(move |x| (y, x))).map(|p| u[p]).sum();
        assert_eq!(unsafe { anchor3(&u.view(), 5, 5) }, s.arg());
    }

    #[test]
    fn zero_noise_keeps_the_observed_centre_and_large_noise_gives_the_mean() {
        let mut rnd = lcg(3);
        let psi = Array2::from_shape_fn((11, 11), |_| 0.4 * (rnd() - 0.5));
        let c = psi[(5, 5)];
        let pts = omni_points(&psi);
        let linear = pts.iter().sum::<f64>() / 25.0;
        let circular = pts.iter().map(|&p| Complex64::from_polar(1.0, p)).sum::<Complex64>().arg();
        for v in VARIANTS {
            // sigma_v^2 = 0: b = 1, the observed centre comes back
            let f = omni(&psi, c, c, (PI, 0.0), v);
            assert_eq!(f.b, 1.0);
            assert!((f.phase - c).abs() < 1e-14, "{v:?}");
            // sigma_v^2 >= var: b = 0, the mean of the 25 kept pixels (linear or circular)
            let f = omni(&psi, c, c, (PI, 10.0), v);
            let want = if v == MmseVariant::Complex { circular } else { linear };
            assert_eq!(f.b, 0.0);
            assert!((f.phase - want).abs() < 1e-14, "{v:?}: {} vs {want}", f.phase);
        }
    }

    #[test]
    fn sigma_range_is_open_below_and_closed_above() {
        // centre (and anchor) 0, two pixels exactly at -psi_xi and +psi_xi, the rest 0
        let mut psi = Array2::zeros((11, 11));
        psi[(3, 3)] = -0.5;
        psi[(3, 4)] = 0.5;
        let f = omni(&psi, 0.0, 0.0, (0.5, 10.0), MmseVariant::Centre);
        assert_eq!(f.count, 24, "-psi_xi is outside, +psi_xi inside");
        assert!((f.phase - 0.5 / 24.0).abs() < 1e-15);
    }

    #[test]
    fn literal_ranges_around_the_revised_centre_anchor_around_phi0() {
        // a 3x3 core at 0, the rest of Omega at 1.0; revised centre 1.0, psi_xi = 0.5
        let mut psi = Array2::from_elem((11, 11), 1.0);
        for y in 4..7 {
            for x in 4..7 {
                psi[(y, x)] = 0.0;
            }
        }
        let stats = (0.5, 10.0);
        // phi_0 = 0: Anchor keeps the 9 core pixels, Literal the 16 others (around 1.0)
        assert_eq!(omni(&psi, 1.0, 0.0, stats, MmseVariant::Anchor).count, 9);
        let lit = omni(&psi, 1.0, 0.0, stats, MmseVariant::Literal);
        assert_eq!(lit.count, 16);
        assert!((lit.phase - 1.0).abs() < 1e-15);
        assert_eq!(omni(&psi, 1.0, 0.0, stats, MmseVariant::Centre).count, 16);
    }

    #[test]
    fn range_and_mean_unwrap_across_pi() {
        // phases at +-(pi - 0.05) around a centre at pi: the mean is pi, not 0
        let mut psi = Array2::from_elem((11, 11), PI - 0.05);
        for x in 0..11 {
            psi[(4, x)] = -PI + 0.05;
        }
        psi[(5, 5)] = PI;
        for v in VARIANTS {
            let f = omni(&psi, PI, PI, (0.5, 10.0), v);
            assert_eq!(f.count, 25, "{v:?}");
            assert!(wrap(f.phase - PI).abs() < 0.05, "{v:?}: phase {}", f.phase);
            assert!(f.phase > -PI && f.phase <= PI);
        }
    }

    #[test]
    fn nothing_in_range_returns_the_range_centre() {
        let mut rnd = lcg(9);
        let psi = Array2::from_shape_fn((11, 11), |_| 1.0 + 0.1 * rnd());
        let f = omni(&psi, -2.0, psi[(5, 5)], (0.2, 0.01), MmseVariant::Centre);
        assert_eq!((f.count, f.b, f.phase), (0, 0.0, -2.0));
    }

    #[test]
    fn centre_value_switch_matters_only_where_revised() {
        let mut rnd = lcg(5);
        let psi = Array2::from_shape_fn((11, 11), |_| 0.6 * (rnd() - 0.5));
        let c = psi[(5, 5)];
        let stats = (1.0, 0.01);
        for v in VARIANTS {
            let observed = omni(&psi, 0.1, c, stats, v);
            let revised = omni(&psi, 0.1, 0.1, stats, v);
            assert_ne!(observed.phase, revised.phase, "{v:?}");
            assert_eq!((observed.b, observed.count), (revised.b, revised.count));
        }
    }

    fn noisy(rows: usize, cols: usize, sigma: f64, seed: u64) -> Array2<f64> {
        let mut rnd = lcg(seed);
        Array2::from_shape_fn((rows, cols), |(y, x)| {
            // Box-Muller
            let (u, v) = (rnd().max(1e-300), rnd());
            wrap(0.3 * x as f64 - 0.2 * y as f64 + sigma * (-2.0 * u.ln()).sqrt() * (2.0 * PI * v).cos())
        })
    }

    fn stages<W: WindowSet>(w: &W, psi: &Array2<f64>, par: bool, v: MmseVariant, coherence: Option<&Array2<f64>>) -> Array2<Filtered> {
        let u = phasors(psi);
        let coarse = crate::model::coarse::narrow_down_all(w, &u);
        let refined = crate::model::refine::refine_all(w, &coarse);
        let sel = crate::model::select::select_all(w, &u, &coarse, &refined);
        let (rev, _) = crate::model::lee::revise::revise_sized(psi.view(), 3, None, false, &AtomicBool::new(false)).unwrap();
        let noise = NoiseConfig::new(4.0).build();
        let inp = MmseInput { psi: psi.view(), phasors: u.view(), reference: rev.view(), coherence: coherence.map(|c| c.view()) };
        if par {
            mmse_par(w, inp, &sel, &noise, CentreValue::Observed, v)
        } else {
            mmse_all(w, inp, &sel, &noise, CentreValue::Observed, v)
        }
    }

    #[test]
    fn parallel_is_bit_identical() {
        let psi = noisy(47, 61, 0.7, 1);
        for v in VARIANTS {
            assert_eq!(stages(&*WINDOW11X11, &psi, false, v, None), stages(&*WINDOW11X11, &psi, true, v, None));
            assert_eq!(stages(&LEE2020, &psi, false, v, None), stages(&LEE2020, &psi, true, v, None));
        }
    }

    /// The whole-image stage walks precomputed offsets ([`Offsets`]); it must equal the per-centre
    /// [`mmse_unchecked`] (point reconstruction from the window set) bit for bit, adaptive strips
    /// included.
    #[test]
    fn offsets_path_equals_mmse_unchecked() {
        fn check<W: WindowSet>(w: &W, psi: &Array2<f64>, v: MmseVariant) {
            let u = phasors(psi);
            let coarse = crate::model::coarse::narrow_down_all(w, &u);
            let refined = crate::model::refine::refine_all(w, &coarse);
            let sel = crate::model::select::select_all(w, &u, &coarse, &refined);
            let noise = NoiseConfig::new(4.0).build();
            let inp = MmseInput { psi: psi.view(), phasors: u.view(), reference: psi.view(), coherence: None };
            let got = mmse_all(w, inp, &sel, &noise, CentreValue::Revised, v);
            let fringe = fringe_for(w, &inp, false, &AtomicBool::new(false)).unwrap();
            let e = W::SIDE / 2;
            for ((a, b), s) in sel.indexed_iter() {
                let (i, j) = (b + e, a + e);
                let stats = noise.stats(s.magnitude);
                let strip = w.strip_rule().map(|r| r.pick(stats.0, fringe.as_ref().map_or(0.0, |k| k[(a, b)])));
                // SAFETY: interior centre
                let want = unsafe { mmse_unchecked(w, &psi.view(), &u.view(), i, j, s.window, strip, psi[(j, i)], psi[(j, i)], s.magnitude, stats, v) };
                assert_eq!(got[(a, b)], want, "centre ({a}, {b}), {v:?}");
            }
        }
        let psi = noisy(41, 53, 0.7, 3);
        for v in VARIANTS {
            check(&*WINDOW11X11, &psi, v);
            check(&LEE2020, &psi, v);
            check(&crate::model::vieira::ADAPTIVE9, &psi, v);
        }
    }

    #[test]
    fn filtering_reduces_the_error_on_noisy_fringes() {
        let (clean, noisy_) = (noisy(64, 64, 0.0, 2), noisy(64, 64, 0.6, 2));
        for v in VARIANTS {
            let out = stages(&*WINDOW11X11, &noisy_, false, v, None);
            let e = 5;
            let (mut before, mut after) = (0.0, 0.0);
            for ((a, b), f) in out.indexed_iter() {
                let t = clean[(a + e, b + e)];
                before += wrap(noisy_[(a + e, b + e)] - t).powi(2);
                after += wrap(f.phase - t).powi(2);
            }
            assert!(after < 0.5 * before, "{v:?}: mse before {before}, after {after}");
            assert!(out.iter().all(|f| f.phase > -PI && f.phase <= PI && (0.0..=1.0).contains(&f.b)));
        }
    }

    #[test]
    fn coherence_raster_is_used_when_given() {
        let psi = noisy(30, 30, 0.5, 4);
        let rho = Array2::from_elem((30, 30), 0.77);
        let f = stages(&*WINDOW11X11, &psi, false, MmseVariant::Complex, Some(&rho));
        assert!(f.iter().all(|f| f.rho == 0.77));
        let f = stages(&*WINDOW11X11, &psi, false, MmseVariant::Complex, None);
        assert!(f.iter().all(|f| f.rho != 0.77 && f.rho > 0.0));
    }

    fn complex_image(rows: usize, cols: usize, seed: u64) -> Vec<num_complex::Complex<f32>> {
        let mut rnd = lcg(seed);
        noisy(rows, cols, 0.8, seed).iter().map(|&p| num_complex::Complex::from_polar(0.5 + rnd() as f32, p as f32)).collect()
    }

    #[test]
    fn full_filter_parallel_matches_sequential_for_every_option() {
        use crate::{lee2020_filter, lee2020_filter_par, FilterOptions};
        let (rows, cols) = (40, 52);
        let z = complex_image(rows, cols, 11);
        let mut rnd = lcg(12);
        let coh: Vec<f64> = (0..rows * cols).map(|_| rnd()).collect();
        let noise = NoiseConfig::new(3.0).build();
        let mut all = Vec::new();
        for variant in VARIANTS {
            all.push(FilterOptions { variant, ..Default::default() });
            all.push(FilterOptions { variant, revise: None, ..Default::default() });
            all.push(FilterOptions { variant, revise: Some(5), trim: Some(4), centre: CentreValue::Revised });
        }
        all.push(FilterOptions { revise: Some(11), variant: MmseVariant::Literal, ..Default::default() });
        for opts in all {
            for c in [None, Some(&coh[..])] {
                let a = lee2020_filter(&*WINDOW11X11, &z, c, rows, cols, &noise, &opts);
                assert_eq!(a.dim(), (rows - 10, cols - 10));
                assert_eq!(a, lee2020_filter_par(&*WINDOW11X11, &z, c, rows, cols, &noise, &opts), "{opts:?}");
                assert_eq!(lee2020_filter(&LEE2020, &z, c, rows, cols, &noise, &opts), lee2020_filter_par(&LEE2020, &z, c, rows, cols, &noise, &opts));
            }
        }
    }

    #[test]
    fn revision_is_skipped_only_where_unused() {
        use crate::{lee2020_filter, FilterOptions};
        let (rows, cols) = (30, 30);
        let z = complex_image(rows, cols, 13);
        let noise = NoiseConfig::new(3.0).build();
        let run = |o: FilterOptions| lee2020_filter(&*WINDOW11X11, &z, None, rows, cols, &noise, &o);
        for variant in [MmseVariant::Anchor, MmseVariant::Complex] {
            let base = FilterOptions { variant, centre: CentreValue::Observed, ..Default::default() };
            assert_eq!(run(base), run(FilterOptions { revise: None, ..base }), "{variant:?} does not use the revision");
            assert_ne!(run(FilterOptions { centre: CentreValue::Revised, ..base }), run(FilterOptions { centre: CentreValue::Revised, revise: None, ..base }));
        }
        for variant in [MmseVariant::Centre, MmseVariant::Literal] {
            let base = FilterOptions { variant, centre: CentreValue::Observed, ..Default::default() };
            assert_ne!(run(base), run(FilterOptions { revise: None, ..base }), "{variant:?} uses the revision");
        }
    }

    #[test]
    fn full_filter_matches_the_stages() {
        use crate::{lee2020_filter, FilterOptions};
        let (rows, cols) = (33, 35);
        let z = complex_image(rows, cols, 21);
        let noise = NoiseConfig::new(5.0).build();
        let w = &*WINDOW11X11;
        let opts = FilterOptions { variant: MmseVariant::Literal, centre: CentreValue::Observed, ..Default::default() };
        let got = lee2020_filter(w, &z, None, rows, cols, &noise, &opts);
        let psi = Array2::from_shape_vec((rows, cols), z.iter().map(|v| v.arg() as f64).collect()).unwrap();
        let u = Array2::from_shape_vec((rows, cols), z.iter().map(|v| {
            let p = v.arg();
            Complex64::new(p.cos() as f64, p.sin() as f64)
        }).collect()).unwrap();
        let (rev, _) = crate::model::lee::revise::revise_sized(psi.view(), 3, None, false, &AtomicBool::new(false)).unwrap();
        let sel = crate::sar_filter(w, &z, rows, cols);
        let inp = MmseInput { psi: psi.view(), phasors: u.view(), reference: rev.view(), coherence: None };
        assert_eq!(got, mmse_all(w, inp, &sel, &noise, CentreValue::Observed, MmseVariant::Literal));
    }

    #[test]
    fn same_returns_one_value_per_pixel() {
        use crate::{lee2020_filter_same, FilterOptions};
        let z = complex_image(20, 23, 31);
        let coh = vec![0.6; 20 * 23];
        let noise = NoiseConfig::new(2.0).build();
        for par in [false, true] {
            let f = lee2020_filter_same(&LEE2020, &z, Some(&coh), 20, 23, &noise, &FilterOptions::default(), par);
            assert_eq!(f.dim(), (20, 23));
        }
    }

    #[test]
    #[should_panic(expected = "revision side")]
    fn revision_larger_than_the_window_is_rejected() {
        let z = complex_image(20, 20, 1);
        let noise = NoiseConfig::new(2.0).build();
        let opts = crate::FilterOptions { revise: Some(11), ..Default::default() };
        crate::lee2020_filter(&*crate::model::vieira::WINDOW9X9, &z, None, 20, 20, &noise, &opts);
    }
}
