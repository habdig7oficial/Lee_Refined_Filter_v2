//! Whole-image [`PreMask::narrow_down`]: sequential and tiled-parallel, both cancellable.
//!
//! Only the interior centres are visited, those whose whole $N \times N$ window lies inside the
//! $R \times C$ image: column $i \in [e, C - e)$, row $j \in [e, R - e)$, $e = \lfloor N/2 \rfloor$.
//! Output element $[r, c]$ belongs to $(j, i) = (r + e, c + e)$.
//!
//! The parallel version splits the output into $b\_h \times b\_w$ tiles processed by the rayon
//! pool; every centre runs the same kernel as the sequential one, so the floating point
//! summation order, and therefore the result, is identical.

use ndarray::{s, Array2, ArrayBase, ArrayView2, Data, Ix2};
use num_complex::Complex64;
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use super::{Narrowed, PreMask};
use crate::Cancelled;
#[cfg(feature = "progress")]
use crate::progress::Stats;
#[cfg(feature = "progress")]
use std::{sync::{Mutex, atomic::{AtomicUsize, Ordering}}, time::{Duration, Instant}};

impl<const N: usize, const PP: usize> PreMask<N, PP> {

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
    pub fn narrow_down_all_cancellable<S: Data<Elem = Complex64>>(
        &self,
        z: &ArrayBase<S, Ix2>,
        cancel: &AtomicBool,
    ) -> Result<Array2<Narrowed>, Cancelled> {
        let e = N / 2;
        let (rows, cols) = z.dim();
        let (out_r, out_c) = Self::interior(rows, cols);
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
                out.push(self.narrow_down(z, c + e, r + e));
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

    /// Parallel [`narrow_down_all`](Self::narrow_down_all), bit-identical results.
    ///
    /// The output is split into tiles of $b\_h \times b\_w$ = `block` centres, processed
    /// independently by the rayon pool. A tile only reads the
    /// $(b\_h + 2e) \times (b\_w + 2e)$ input patch around it
    /// ($16 (b\_h + 2e)(b\_w + 2e)$ bytes of `Complex64`, $\approx 50$ KiB for $32 \times 64$
    /// and $N = 11$), which stays in L1/L2 while its $4 (2 PP - 1)$ samples per centre are
    /// gathered, instead of streaming whole rows through the cache.
    /// Every centre runs the same kernel as the sequential version, so the floating point
    /// summation order and hence the results are identical.
    pub fn narrow_down_par<S>(&self, z: &ArrayBase<S, Ix2>, block: (usize, usize)) -> Array2<Narrowed>
    where
        S: Data<Elem = Complex64> + Sync,
    {
        self.narrow_down_par_cancellable(z, block, &AtomicBool::new(false)).unwrap()
    }

    /// [`narrow_down_par`](Self::narrow_down_par) that stops with [`Cancelled`] once `cancel`
    /// is set (checked before every tile; tiles already running finish).
    pub fn narrow_down_par_cancellable<S>(
        &self,
        z: &ArrayBase<S, Ix2>,
        block: (usize, usize),
        cancel: &AtomicBool,
    ) -> Result<Array2<Narrowed>, Cancelled>
    where
        S: Data<Elem = Complex64> + Sync,
    {
        let e = N / 2;
        let (bh, bw) = (block.0.max(1), block.1.max(1));
        let (rows, cols) = z.dim();
        let (out_r, out_c) = Self::interior(rows, cols);
        let z: ArrayView2<Complex64> = z.view();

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
                        buf.push(self.narrow_down(&z, c + e, r + e));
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mask_list;

    /// Parallel tiled version equals the sequential one bit for bit, for any tiling.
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
            for block in [(1, 1), (3, 7), (8, 8), (32, 64), (1000, 1000)] {
                assert_eq!(m.pre.narrow_down_par(&z, block), seq, "block {block:?}");
            }
            assert_eq!(m9.pre.narrow_down_par(&z, (5, 6)), m9.pre.narrow_down_all(&z));
            // interior centres: same as the per-pixel call
            for ((r, c), n) in seq.indexed_iter() {
                assert_eq!(*n, m.pre.narrow_down(&z, c + 5, r + 5));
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
        let go = AtomicBool::new(false);
        assert_eq!(m.pre.narrow_down_par_cancellable(&z, (8, 8), &go).unwrap(), m.pre.narrow_down_all(&z));
    }
}
