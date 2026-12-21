//! Coarse step of (Lee et al., 2020), Sec. III: the best of the 4 preprocessing windows per
//! centre, for any [`WindowSet`].
//!
//! For each centre and each preprocessing window $K\_s$,
//!
//! $$h\_s = \big\vert \langle e^{j\psi\_z} \rangle\_{K\_s} \big\vert, \qquad
//!   \hat s = \arg\max\_s h\_s \ \text{(lowest } s \text{ on ties)},$$
//!
//! and the centre gets the initial window $q\_0(\hat s)$ and the homogeneity $h = h\_{\hat s}$
//! ([`Narrowed`]). $h\_\Omega^2$ of the omnidirectional window is accumulated in the same pass
//! (it is consumed by [`select`](super::select)).
//!
//! # Shared points
//!
//! The 4 windows and $\Omega$ overlap. The union is split into atoms $A\_a$, the points whose
//! membership mask is exactly $a$ (bit $s$ = in $K\_s$, bit 4 = in $\Omega$), see [`Atoms`].
//! Each atom is read and summed once, then added to every window it belongs to:
//!
//! $$\Sigma\_s = \sum\_{a \ni s} \Sigma\_{A\_a}, \qquad \Sigma\_\Omega = \sum\_{a \ni \Omega} \Sigma\_{A\_a}.$$
//!
//! Same values as summing each window point by point (each point of a window lies in exactly
//! one of its atoms); only the grouping of the additions changes. $U$ reads per centre instead
//! of $\sum\_s \vert K\_s \vert + \vert \Omega \vert$ (vieira $11 \times 11$: 121 vs. 269).
//!
//! # Whole image
//!
//! Only the interior centres are visited, those whose whole $N \times N$ neighbourhood lies
//! inside the $R \times C$ image: column $i \in [e, C - e)$, row $j \in [e, R - e)$,
//! $e = \lfloor N/2 \rfloor$. Output element $[r, c]$ belongs to $(j, i) = (r + e, c + e)$.
//!
//! The parallel version splits the output into $b\_h \times b\_w$ tiles processed by the rayon
//! pool; every centre runs the same kernel as the sequential one, so the floating point
//! summation order, and therefore the result, is identical.

use ndarray::{s, Array2, ArrayBase, ArrayView2, Data, Ix2};
use num_complex::Complex64;
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use super::vieira::{PreMask, ATOM_MASKS, OMNI_BIT, PRE_WINDOWS};
use super::windows::{Atoms, WindowSet};
use crate::Cancelled;
#[cfg(feature = "progress")]
use crate::progress::Stats;
#[cfg(feature = "progress")]
use std::{sync::{Mutex, atomic::{AtomicUsize, Ordering}}, time::{Duration, Instant}};

/// Result of the coarse step for one centre.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Narrowed {
    /// Winning preprocessing window (sector), 0..4.
    pub sector: usize,
    /// Initial directional window $q\_0$ of that sector
    /// ([`WindowSet::pre_window`]).
    pub window: usize,
    /// $\vert \langle e^{j\psi\_z} \rangle \vert\_{max}$, 0 if no sample was valid.
    pub magnitude: f64,
    /// $h\_\Omega^2 = \vert \langle e^{j\psi\_z} \rangle\_\Omega \vert^2$ over the $5 \times 5$
    /// omnidirectional window, computed here while the neighbourhood is in cache and consumed by
    /// [`select`](super::select). Kept squared: the selection compares $h^2$ and only the winner
    /// pays a square root. 0 if no sample was valid.
    pub omni_h2: f64,
}

/// The coarse kernel on explicit atoms: sums every atom once, adds it to its windows, and keeps
/// the sector with the largest $\vert \Sigma\_s / n\_s \vert$. `get(dx, dy)` returns the sample
/// relative to the centre (`None` = outside the image; each mean then uses its number of valid
/// samples), `pre_window(s)` the initial window of sector $s$.
#[inline(always)]
pub fn narrow_down_atoms(atoms: Atoms<'_>, pre_window: impl Fn(usize) -> usize, mut get: impl FnMut(i32, i32) -> Option<Complex64>) -> Narrowed {
    let zero = Complex64::new(0.0, 0.0);
    let (mut sec, mut cnt) = ([zero; PRE_WINDOWS], [0u32; PRE_WINDOWS]);
    let (mut so, mut co) = (zero, 0u32);
    for m in 1..ATOM_MASKS {
        let (a, b) = (atoms.start[m] as usize, atoms.start[m + 1] as usize);
        if a == b {
            continue;
        }
        let (mut acc, mut n) = (zero, 0u32);
        for &(dx, dy) in &atoms.points[a..b] {
            if let Some(v) = get(dx as i32, dy as i32) {
                acc += v;
                n += 1;
            }
        }
        for s in 0..PRE_WINDOWS {
            if m >> s & 1 == 1 {
                sec[s] += acc;
                cnt[s] += n;
            }
        }
        if m & OMNI_BIT != 0 {
            so += acc;
            co += n;
        }
    }
    finish(&sec, &cnt, so, co, pre_window)
}

/// The decision of the coarse kernel from the window sums $\Sigma\_s$, their counts, and $\Omega$'s.
#[inline(always)]
fn finish(sec: &[Complex64; PRE_WINDOWS], cnt: &[u32; PRE_WINDOWS], so: Complex64, co: u32, pre_window: impl Fn(usize) -> usize) -> Narrowed {
    // $\hat s = \arg\max_s \vert \Sigma_s / n_s \vert^2$, lowest $s$ on ties.
    let (mut best_q, mut best) = (0usize, -1.0f64);
    for s in 0..PRE_WINDOWS {
        if cnt[s] > 0 {
            let n = cnt[s] as f64;
            let m2 = sec[s].norm_sqr() / (n * n);
            if m2 > best {
                best = m2;
                best_q = s;
            }
        }
    }
    Narrowed {
        sector: best_q,
        window: pre_window(best_q),
        magnitude: if best > 0.0 { best.sqrt() } else { 0.0 },
        omni_h2: if co > 0 { so.norm_sqr() / (co as f64 * co as f64) } else { 0.0 },
    }
}

/// The atoms as linear element offsets $\Delta y\, s\_0 + \Delta x\, s\_1$ for one pair of strides,
/// in [`Atoms`] order: atom $m$ is `offs[start[m]..start[m + 1]]`. The whole-image drivers visit
/// only interior centres, where every point is inside the image, so they read through these with
/// no bounds check and no `Option` per point; the counts are the atom sizes. Same points, same
/// order: bit-identical to [`narrow_down_atoms`].
pub(crate) struct AtomOffsets {
    offs: Vec<isize>,
    start: [usize; ATOM_MASKS + 1],
}

impl AtomOffsets {
    pub(crate) fn new(atoms: Atoms<'_>, s0: isize, s1: isize) -> Self {
        let mut start = [0usize; ATOM_MASKS + 1];
        let mut offs = Vec::new();
        for m in 1..ATOM_MASKS {
            let (a, b) = (atoms.start[m] as usize, atoms.start[m + 1] as usize);
            offs.extend(atoms.points[a..b].iter().map(|&(dx, dy)| dy as isize * s0 + dx as isize * s1));
            start[m + 1] = offs.len();
        }
        start[1] = 0;
        Self { offs, start }
    }
}

/// [`narrow_down_atoms`] for a centre whose whole window lies inside the image, read from the
/// centre's element pointer `p` through [`AtomOffsets`].
///
/// # Safety
///
/// `p.offset(o)` must be inside the image for every offset `o`.
#[inline(always)]
pub(crate) unsafe fn narrow_down_interior(ao: &AtomOffsets, pre_window: impl Fn(usize) -> usize, p: *const Complex64) -> Narrowed {
    let zero = Complex64::new(0.0, 0.0);
    let (mut sec, mut cnt) = ([zero; PRE_WINDOWS], [0u32; PRE_WINDOWS]);
    let (mut so, mut co) = (zero, 0u32);
    for m in 1..ATOM_MASKS {
        let (a, b) = (ao.start[m], ao.start[m + 1]);
        if a == b {
            continue;
        }
        let mut acc = zero;
        for &o in &ao.offs[a..b] {
            // SAFETY: forwarded from the caller.
            acc += unsafe { *p.offset(o) };
        }
        let n = (b - a) as u32;
        for s in 0..PRE_WINDOWS {
            if m >> s & 1 == 1 {
                sec[s] += acc;
                cnt[s] += n;
            }
        }
        if m & OMNI_BIT != 0 {
            so += acc;
            co += n;
        }
    }
    finish(&sec, &cnt, so, co, pre_window)
}

/// The whole-image kernel of `w`: [`narrow_down_interior`] (every centre the drivers visit is
/// interior).
fn interior_kernel<'a, W: WindowSet>(w: &'a W, z: &ArrayView2<Complex64>) -> impl Fn(&ArrayView2<Complex64>, usize, usize) -> Narrowed + Sync + 'a {
    let (s0, s1) = (z.strides()[0], z.strides()[1]);
    let ao = AtomOffsets::new(w.atoms(), s0, s1);
    move |z: &ArrayView2<Complex64>, i: usize, j: usize| {
        debug_assert!(W::fits(z.dim(), i, j));
        // SAFETY: the drivers visit interior centres only, so every offset of the window is inside `z`.
        unsafe { narrow_down_interior(&ao, |s| w.pre_window(s), z.as_ptr().offset(j as isize * s0 + i as isize * s1)) }
    }
}

/// $e^{j\psi}$ at offset $(\Delta x, \Delta y)$ from column `i`, row `j`, `None` outside `z`.
#[inline(always)]
fn sample<S: Data<Elem = Complex64>>(z: &ArrayBase<S, Ix2>, i: usize, j: usize, dx: i32, dy: i32) -> Option<Complex64> {
    let px = i.checked_add_signed(dx as isize)?;
    let py = j.checked_add_signed(dy as isize)?;
    z.get((py, px)).copied()
}

// ---------------------------------------------------------------------------
// Any window set
// ---------------------------------------------------------------------------

/// Coarse kernel of window set `w` on samples given by `get` (see [`narrow_down_atoms`]).
#[inline]
pub fn narrow_down_with<W: WindowSet>(w: &W, get: impl FnMut(i32, i32) -> Option<Complex64>) -> Narrowed {
    narrow_down_atoms(w.atoms(), |s| w.pre_window(s), get)
}

/// Coarse kernel of `w` on an image of $e^{j\psi\_z}$, centred at column `i`, row `j`.
#[inline]
pub fn narrow_down<W: WindowSet, S: Data<Elem = Complex64>>(w: &W, z: &ArrayBase<S, Ix2>, i: usize, j: usize) -> Narrowed {
    narrow_down_with(w, |dx, dy| sample(z, i, j, dx, dy))
}

/// Sequential [`narrow_down`] over every interior centre of `z`.
pub fn narrow_down_all<W: WindowSet, S: Data<Elem = Complex64>>(w: &W, z: &ArrayBase<S, Ix2>) -> Array2<Narrowed> {
    narrow_down_all_cancellable(w, z, &AtomicBool::new(false)).unwrap()
}

/// [`narrow_down_all`] that stops with [`Cancelled`] once `cancel` is set (checked once per row).
pub fn narrow_down_all_cancellable<W: WindowSet, S: Data<Elem = Complex64>>(w: &W, z: &ArrayBase<S, Ix2>, cancel: &AtomicBool) -> Result<Array2<Narrowed>, Cancelled> {
    let z = z.view();
    image_all(W::SIDE / 2, &z, interior_kernel(w, &z), cancel)
}

/// Parallel [`narrow_down_all`] on tiles of `block` centres, bit-identical.
pub fn narrow_down_par<W: WindowSet, S: Data<Elem = Complex64> + Sync>(w: &W, z: &ArrayBase<S, Ix2>, block: (usize, usize)) -> Array2<Narrowed> {
    narrow_down_par_cancellable(w, z, block, &AtomicBool::new(false)).unwrap()
}

/// [`narrow_down_par`] that stops with [`Cancelled`] once `cancel` is set (checked before every
/// tile).
pub fn narrow_down_par_cancellable<W: WindowSet, S: Data<Elem = Complex64> + Sync>(
    w: &W,
    z: &ArrayBase<S, Ix2>,
    block: (usize, usize),
    cancel: &AtomicBool,
) -> Result<Array2<Narrowed>, Cancelled> {
    let z = z.view();
    image_par(W::SIDE / 2, &z, block, interior_kernel(w, &z), cancel)
}

// ---------------------------------------------------------------------------
// vieira's PreMask (kept API)
// ---------------------------------------------------------------------------

impl<const N: usize, const PP: usize> PreMask<N, PP> {
    /// For each premask window, averages the samples returned by `get(dx, dy)` (relative to the
    /// centre pixel, `None` = outside the image) and keeps the window with the largest
    /// $\vert \langle e^{j\psi\_z} \rangle \vert$; lowest window on ties. See the
    /// [module docs](self).
    pub fn narrow_down_with(&self, get: impl FnMut(i32, i32) -> Option<Complex64>) -> Narrowed {
        narrow_down_atoms(self.atoms(), |s| self.sector_center_window(s), get)
    }

    /// [`narrow_down_with`](Self::narrow_down_with) on an image of $e^{j\psi\_z}$ centred at
    /// column `i`, row `j`. Pixels outside the image are skipped and each mean uses its number
    /// of valid samples.
    pub fn narrow_down<S: Data<Elem = Complex64>>(&self, z: &ArrayBase<S, Ix2>, i: usize, j: usize) -> Narrowed {
        self.narrow_down_with(|dx, dy| sample(z, i, j, dx, dy))
    }

    /// Output shape $(R - 2e,\ C - 2e)$, $e = \lfloor N/2 \rfloor$: the centres whose whole
    /// $N \times N$ window lies inside an $R \times C$ image (0 if the image is smaller).
    pub const fn interior(rows: usize, cols: usize) -> (usize, usize) {
        let e = N / 2;
        (rows.saturating_sub(2 * e), cols.saturating_sub(2 * e))
    }

    /// Sequential [`narrow_down`](Self::narrow_down) over every interior centre of `z`,
    /// row-major. Element $[r, c]$ belongs to column $i = c + e$, row $j = r + e$.
    pub fn narrow_down_all<S: Data<Elem = Complex64>>(&self, z: &ArrayBase<S, Ix2>) -> Array2<Narrowed> {
        self.narrow_down_all_cancellable(z, &AtomicBool::new(false)).unwrap()
    }

    /// [`narrow_down_all`](Self::narrow_down_all) that stops with [`Cancelled`] once `cancel`
    /// is set (checked once per output row).
    pub fn narrow_down_all_cancellable<S: Data<Elem = Complex64>>(&self, z: &ArrayBase<S, Ix2>, cancel: &AtomicBool) -> Result<Array2<Narrowed>, Cancelled> {
        image_all(N / 2, &z.view(), |z, i, j| self.narrow_down(z, i, j), cancel)
    }

    /// Parallel [`narrow_down_all`](Self::narrow_down_all), bit-identical results.
    ///
    /// The output is split into tiles of $b\_h \times b\_w$ = `block` centres, processed
    /// independently by the rayon pool. A tile only reads the
    /// $(b\_h + 2e) \times (b\_w + 2e)$ input patch around it
    /// ($16 (b\_h + 2e)(b\_w + 2e)$ bytes of `Complex64`, $\approx 50$ KiB for $32 \times 64$
    /// and $N = 11$), which stays in L1/L2 while its samples are gathered, instead of streaming
    /// whole rows through the cache.
    pub fn narrow_down_par<S: Data<Elem = Complex64> + Sync>(&self, z: &ArrayBase<S, Ix2>, block: (usize, usize)) -> Array2<Narrowed> {
        self.narrow_down_par_cancellable(z, block, &AtomicBool::new(false)).unwrap()
    }

    /// [`narrow_down_par`](Self::narrow_down_par) that stops with [`Cancelled`] once `cancel`
    /// is set (checked before every tile; tiles already running finish).
    pub fn narrow_down_par_cancellable<S: Data<Elem = Complex64> + Sync>(
        &self,
        z: &ArrayBase<S, Ix2>,
        block: (usize, usize),
        cancel: &AtomicBool,
    ) -> Result<Array2<Narrowed>, Cancelled> {
        image_par(N / 2, &z.view(), block, |z, i, j| self.narrow_down(z, i, j), cancel)
    }
}

// ---------------------------------------------------------------------------
// Image loops, shared by every kernel
// ---------------------------------------------------------------------------

/// `kernel(z, i, j)` for every interior centre (half extent `e`), row-major.
fn image_all<K>(e: usize, z: &ArrayView2<Complex64>, kernel: K, cancel: &AtomicBool) -> Result<Array2<Narrowed>, Cancelled>
where
    K: Fn(&ArrayView2<Complex64>, usize, usize) -> Narrowed,
{
    let (rows, cols) = z.dim();
    let (out_r, out_c) = (rows.saturating_sub(2 * e), cols.saturating_sub(2 * e));
    #[cfg(feature = "progress")]
    let (t0, mut total) = (Instant::now(), Stats::default());

    let mut out = Vec::with_capacity(out_r * out_c);
    for r in 0..out_r {
        if cancel.load(AtomicOrdering::Relaxed) {
            return Err(Cancelled);
        }
        #[cfg(feature = "progress")]
        let (start, tr) = (out.len(), Instant::now());
        for c in 0..out_c {
            out.push(kernel(z, c + e, r + e));
        }
        #[cfg(feature = "progress")]
        {
            let st = Stats::of(&out[start..]);
            total.merge(&st);
            eprintln!(
                "[narrow_down] row {:>5}/{out_r} in {:>9.3?}: {st} | {} pixels left",
                r + 1, tr.elapsed(), (out_r - r - 1) * out_c
            );
        }
    }
    #[cfg(feature = "progress")]
    eprintln!("[narrow_down] sequential: {} pixels, {total}, took {:.3?}", total.count(), t0.elapsed());

    Ok(Array2::from_shape_vec((out_r, out_c), out).unwrap())
}

/// Tiled parallel [`image_all`], bit-identical (same kernel per centre).
fn image_par<K>(e: usize, z: &ArrayView2<Complex64>, block: (usize, usize), kernel: K, cancel: &AtomicBool) -> Result<Array2<Narrowed>, Cancelled>
where
    K: Fn(&ArrayView2<Complex64>, usize, usize) -> Narrowed + Sync,
{
    let (bh, bw) = (block.0.max(1), block.1.max(1));
    let (rows, cols) = z.dim();
    let (out_r, out_c) = (rows.saturating_sub(2 * e), cols.saturating_sub(2 * e));

    // Tile origins $(r_0, c_0)$, row-major.
    let tiles: Vec<(usize, usize)> = (0..out_r)
        .step_by(bh)
        .flat_map(|r0| (0..out_c).step_by(bw).map(move |c0| (r0, c0)))
        .collect();

    #[cfg(feature = "progress")]
    let (t0, left, workers) = {
        let nt = rayon::current_num_threads();
        eprintln!(
            "[narrow_down_par] {out_r} x {out_c} centres in {} tiles of {bh} x {bw} on {nt} threads",
            tiles.len()
        );
        let workers: Vec<Mutex<(usize, usize, Duration, Stats)>> =
            (0..nt).map(|_| Mutex::new(Default::default())).collect();
        (Instant::now(), AtomicUsize::new(out_r * out_c), workers)
    };

    let done: Vec<((usize, usize), (usize, usize), Vec<Narrowed>)> = tiles
        .par_iter()
        .map(|&(r0, c0)| {
            if cancel.load(AtomicOrdering::Relaxed) {
                return Err(Cancelled);
            }
            #[cfg(feature = "progress")]
            let tt = Instant::now();
            let (h, w) = ((out_r - r0).min(bh), (out_c - c0).min(bw));
            let mut buf = Vec::with_capacity(h * w);
            for r in r0..r0 + h {
                for c in c0..c0 + w {
                    buf.push(kernel(z, c + e, r + e));
                }
            }
            #[cfg(feature = "progress")]
            {
                let (dt, st) = (tt.elapsed(), Stats::of(&buf));
                let id = rayon::current_thread_index().unwrap_or(0);
                let rem = left.fetch_sub(h * w, Ordering::Relaxed) - h * w;
                {
                    let mut wk = workers[id].lock().unwrap();
                    wk.0 += 1;
                    wk.1 += h * w;
                    wk.2 += dt;
                    wk.3.merge(&st);
                }
                eprintln!(
                    "[narrow_down_par] worker {id:>2} tile ({r0:>5}, {c0:>5}) {h}x{w} in {dt:>9.3?}: {st} | {rem} pixels left"
                );
            }
            Ok(((r0, c0), (h, w), buf))
        })
        .collect::<Result<_, _>>()?;

    // Uninitialised output: the tiles partition $[0, R') \times [0, C')$, so every
    // element is written exactly once below and default-filling it first would be wasted.
    let mut out = Array2::<Narrowed>::uninit((out_r, out_c));
    for ((r0, c0), (h, w), buf) in done {
        ArrayView2::from_shape((h, w), &buf)
            .unwrap()
            .assign_to(out.slice_mut(s![r0..r0 + h, c0..c0 + w]));
    }
    // SAFETY: the tiles cover every $(r, c)$ with $r < R'$, $c < C'$ (origins step by
    // $b_h, b_w$ and sizes are clipped to the edge), so all elements are initialised.
    let out = unsafe { out.assume_init() };

    #[cfg(feature = "progress")]
    {
        let mut total = Stats::default();
        for (id, wk) in workers.iter().enumerate() {
            let (tiles, px, busy, st) = *wk.lock().unwrap();
            total.merge(&st);
            eprintln!("[narrow_down_par] worker {id:>2}: {tiles} tiles, {px} pixels, busy {busy:.3?}: {st}");
        }
        eprintln!("[narrow_down_par] parallel: {} pixels, {total}, took {:.3?}", total.count(), t0.elapsed());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mask_list;

    /// Parallel tiled version equals the sequential one bit for bit, for any tiling; the
    /// generic path equals vieira's `PreMask` methods.
    #[test]
    fn narrow_down_par_matches_sequential() {
        let m = mask_list!(11, 3.0);
        let m9 = mask_list!(9, 3.0);
        for (rows, cols) in [(11, 11), (37, 53), (64, 20), (5, 40)] {
            let z = Array2::from_shape_fn((rows, cols), |(y, x)| {
                let (x, y) = (x as f64, y as f64);
                Complex64::from_polar(1.0, 0.9 * x - 0.4 * y + 0.03 * x * y + (7.0 * x * y).sin())
            });
            let seq = m.pre.narrow_down_all(&z);
            assert_eq!(seq.dim(), (rows.saturating_sub(10), cols.saturating_sub(10)));
            assert_eq!(narrow_down_all(&m, &z), seq);
            for block in [(1, 1), (3, 7), (8, 8), (32, 64), (1000, 1000)] {
                assert_eq!(m.pre.narrow_down_par(&z, block), seq, "block {block:?}");
                assert_eq!(narrow_down_par(&m, &z, block), seq, "block {block:?}");
            }
            assert_eq!(m9.pre.narrow_down_par(&z, (5, 6)), m9.pre.narrow_down_all(&z));
            // interior centres: same as the per-pixel call
            for ((r, c), n) in seq.indexed_iter() {
                assert_eq!(*n, m.pre.narrow_down(&z, c + 5, r + 5));
            }
            // the paper's windows, and a non-contiguous view (other strides): the offset path
            // equals the checked per-pixel kernel
            let lee = &crate::model::lee::LEE2020;
            let zt = z.t();
            for v in [z.view(), zt] {
                let all = narrow_down_all(lee, &v);
                assert_eq!(narrow_down_par(lee, &v, (3, 7)), all);
                for ((r, c), n) in all.indexed_iter() {
                    assert_eq!(*n, narrow_down(lee, &v, c + 5, r + 5));
                }
            }
        }
    }

    #[test]
    fn cancelled_before_start() {
        let m = mask_list!(11, 3.0);
        let z = Array2::from_elem((40, 40), Complex64::new(1.0, 0.0));
        let stop = AtomicBool::new(true);
        assert_eq!(m.pre.narrow_down_all_cancellable(&z, &stop), Err(Cancelled));
        assert_eq!(m.pre.narrow_down_par_cancellable(&z, (8, 8), &stop), Err(Cancelled));
        assert_eq!(narrow_down_par_cancellable(&m, &z, (8, 8), &stop), Err(Cancelled));
        let go = AtomicBool::new(false);
        assert_eq!(m.pre.narrow_down_par_cancellable(&z, (8, 8), &go).unwrap(), m.pre.narrow_down_all(&z));
    }
}
