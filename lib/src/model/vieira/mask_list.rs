//! Fine directional windows $S\_1(\theta\_q)$: compile-time construction and runtime access.
//!
//! For an odd $N$ and strip width $w$, window $q \in [0, m)$, $m = 2(N - 1)$, is the strip
//!
//! $$S\_1(\theta\_q) = \Big\\{ (x, y) \in [-e, e]^2 \cap \mathbb{Z}^2 :
//!   \vert x \sin\theta\_q - y \cos\theta\_q \vert \le \tfrac{w}{2} \Big\\},
//!   \qquad \theta\_q = \frac{q\pi}{m},\ e = \lfloor N/2 \rfloor.$$
//!
//! Only $q \in [0, \frac{N-1}{2}]$ ($\theta \in [0, \frac{\pi}{4}]$) is stored, as half-plane
//! lists; the others are rebuilt with [`symmetry`](super::symmetry):
//! $\sigma$ maps $\theta \mapsto \frac{\pi}{2} - \theta$ and $\rho$ maps $q \mapsto q + (N - 1)$.
//!
//! Construction is three `const` passes, so the tables have exact sizes:
//! 1. [`total_points`]: $P = \sum\_{idx} (1 + \vert H \cap S\_1(\theta\_{idx}) \vert)$;
//! 2. [`build_points`]: the flat `[Point<i8>; P]`, per stored mask the origin then the half-plane
//!    row-major;
//! 3. [`build_plans`]: one [`Plan`] (slice + $D\_4$ element) per window $q$.
//!
//! [`mask_list!`](crate::mask_list) runs them and bundles the result with the
//! [`PreMask`] and the [`cck`](super::cck) table.

use super::{Point, PreMask, cck::cck_len, geometry::*, symmetry::{dispatch, Kind}};
use core::ops::{AddAssign, Div};
use ndarray::{ArrayBase, Data, Ix2};
use num_traits::Zero;

// ---------------------------------------------------------------------------
// Compile-time passes
// ---------------------------------------------------------------------------

/// Half-plane point count (origin excluded) of stored mask `idx`.
const fn half_count<const N: usize>(idx: usize, w: f64) -> usize {
    let t = stored_angle(N, idx);
    let (s, c) = (crate::util::sin(t), crate::util::cos(t));
    let e = half_extent::<N>();
    let mut count = 0;
    let mut y = -e;
    while y <= e {
        let mut x = -e;
        while x <= e {
            if is_half(x, y) && in_strip(x, y, s, c, w) {
                count += 1;
            }
            x += 1;
        }
        y += 1;
    }
    count
}

/// Start offset of stored mask `idx` in the flat array. Each stored mask
/// occupies `1 + half_count` slots (origin first, then the half-plane).
const fn offset_of<const N: usize>(idx: usize, w: f64) -> usize {
    let mut o = 0;
    let mut i = 0;
    while i < idx {
        o += 1 + half_count::<N>(i, w);
        i += 1;
    }
    o
}

/// Pass 1: total number of stored points (P), origins included.
pub const fn total_points<const N: usize>(w: f64) -> usize {
    offset_of::<N>(stored_masks(N), w)
}

/// Pass 2: fill the flat, exactly-sized point array (P = total_points).
/// Per stored mask: the origin, then the half-plane points in row-major order.
pub const fn build_points<const N: usize, const P: usize>(w: f64) -> [Point<i8>; P] {
    let e = half_extent::<N>();
    let mut out = [(0i8, 0i8); P];
    let mut k = 0;
    let mut idx = 0;
    while idx < stored_masks(N) {
        let t = stored_angle(N, idx);
        let (s, c) = (crate::util::sin(t), crate::util::cos(t));

        assert!(k < P, "P is smaller than the number of points");
        out[k] = (0, 0); // origin first
        k += 1;

        let mut y = -e;
        while y <= e {
            let mut x = -e;
            while x <= e {
                if is_half(x, y) && in_strip(x, y, s, c, w) {
                    assert!(k < P, "P is smaller than the number of points");
                    out[k] = (x as i8, y as i8);
                    k += 1;
                }
                x += 1;
            }
            y += 1;
        }
        idx += 1;
    }
    assert!(k == P, "P does not match the number of points");
    out
}

/// Everything `iter_win` needs for one window, resolved at compile time: the slice
/// `points[start..end]` of its stored mask and the $D\_4$ element rebuilding it.
#[derive(Clone, Copy)]
pub struct Plan {
    start: u16,
    end: u16,
    kind: Kind,
}

/// Pass 3: one `Plan` per window q = 0..M (M = total_windows(N)).
pub const fn build_plans<const N: usize, const M: usize>(w: f64) -> [Plan; M] {
    let _ = stored_masks(N); // validates N
    assert!(M == total_windows(N), "M must equal 2 * (N - 1)");
    let h = N - 1; // m/2
    let quarter = h / 2; // m/4 (N odd)
    let mut out = [Plan { start: 0, end: 0, kind: Kind::Id }; M];
    let mut q = 0;
    while q < M {
        let rotate = q >= h;
        let r = if rotate { q - h } else { q };
        let (idx, reflect) = if r <= quarter { (r, false) } else { (h - r, true) };
        let start = offset_of::<N>(idx, w);
        let end = offset_of::<N>(idx + 1, w);
        assert!(end <= u16::MAX as usize, "too many points for u16 offsets");
        let kind = match (reflect, rotate) {
            (false, false) => Kind::Id,
            (true, false) => Kind::Reflect,
            (false, true) => Kind::Rotate,
            (true, true) => Kind::ReflectRotate,
        };
        out[q] = Plan { start: start as u16, end: end as u16, kind };
        q += 1;
    }
    out
}

// ---------------------------------------------------------------------------
// Runtime side: tiny, cache-friendly window list + D4 reconstruction
// ---------------------------------------------------------------------------

/// The $m = 2(N - 1)$ fine windows, the $C\_{ck}$ table and the [`PreMask`] of an
/// $N \times N$ window. Built at compile time with [`mask_list!`](crate::mask_list).
#[derive(Clone, Copy)]
pub struct MaskList<const N: usize, const PP: usize> {
    points: &'static [Point<i8>],
    plans: &'static [Plan],
    /// Radial $C\_{ck}$ table, see [`cck_table`](super::cck::cck_table); read it with [`MaskList::cck`].
    cck: &'static [f64],
    /// IDW weights of the refinement, [`idw_table`](super::cck::idw_table): $C\_{ck}$ with
    /// $T\_{r^2 = 0} = 0$. Read it with [`MaskList::idw`].
    idw: &'static [f64],
    /// 4 coarse windows that pick the sector; see `PreMask`.
    pub pre: PreMask<N, PP>,
}

impl<const N: usize, const PP: usize> MaskList<N, PP> {
    pub const fn new(
        points: &'static [Point<i8>],
        plans: &'static [Plan],
        cck: &'static [f64],
        idw: &'static [f64],
        pre: PreMask<N, PP>,
    ) -> Self {
        assert!(cck.len() == cck_len(N), "cck table must have 2e^2 + 1 entries");
        assert!(N >= OMNI_SIZE, "N must be at least the omnidirectional window size (5)");
        assert!(idw.len() == cck.len(), "idw table must match the cck table");
        Self { points, plans, cck, idw, pre }
    }

    /// $C\_{ck}(\Delta x, \Delta y) = \frac{1}{\sqrt{\Delta x^2 + \Delta y^2}}$ for an offset
    /// inside the $N \times N$ window (e.g. the ones given by `iter_win`).
    #[inline(always)]
    pub fn cck(&self, dx: i32, dy: i32) -> f64 {
        self.cck[(dx * dx + dy * dy) as usize]
    }

    /// IDW weight $c\_{ck}$ of the refinement (eq. 10): $\frac{1}{\sqrt{\Delta x^2 + \Delta y^2}}$,
    /// and $0$ at the centre (see [`idw_table`](super::cck::idw_table)).
    #[inline(always)]
    pub fn idw(&self, dx: i32, dy: i32) -> f64 {
        self.idw[(dx * dx + dy * dy) as usize]
    }

    /// The IDW table $T\_{idw}[r^2]$ itself.
    pub const fn idw_table(&self) -> &'static [f64] {
        self.idw
    }

    /// The radial table $T[r^2]$ itself.
    pub const fn cck_table(&self) -> &'static [f64] {
        self.cck
    }

    /// m = 2(N-1) directional windows, q = 0..m.
    pub const fn num_windows(&self) -> usize {
        total_windows(N)
    }

    /// Index of the $5 \times 5$ omnidirectional window $\Omega$ (Lee et al., 2020, Fig. 3):
    /// $q\_\Omega = m$, right after the $m$ directional ones, so $q \in [0, m]$ covers all
    /// $m + 1$ candidate windows (21 for $N = 11$). [`iter_win`](Self::iter_win),
    /// [`len`](Self::len), [`sum_at_unchecked`](Self::sum_at_unchecked) and
    /// [`mean_at`](Self::mean_at) accept it; [`angle`](Self::angle) does not ($\Omega$ has
    /// no direction).
    pub const fn omni(&self) -> usize {
        total_windows(N)
    }

    /// Angle of window $q$: $\theta\_q = \frac{q\pi}{m}$.
    pub const fn angle(&self, q: usize) -> f64 {
        stored_angle(N, q)
    }

    /// Bytes of point storage actually kept in memory (masks + premask).
    pub const fn stored_bytes(&self) -> usize {
        self.points.len() * core::mem::size_of::<Point<i8>>() + self.pre.stored_bytes()
            + self.cck.len() * core::mem::size_of::<f64>()
    }

    /// Premask (coarse window) whose sector contains fine window q.
    pub const fn premask_of(&self, q: usize) -> usize {
        self.pre.sector_of(q)
    }

    /// $\vert S\_1(\theta\_q) \vert$ for window $q$ (origin + both halves), or
    /// $\vert \Omega \vert = 25$ for $q = $ [`omni`](Self::omni).
    pub const fn len(&self, q: usize) -> usize {
        if q == self.omni() {
            return OMNI_LEN;
        }
        let p = self.plans[q];
        2 * (p.end - p.start) as usize - 1
    }

    /// Visit every relative coordinate $(\Delta x, \Delta y)$ of $S\_1(\theta\_q)$, or of
    /// $\Omega$ for $q = $ [`omni`](Self::omni). The window is resolved once per call (one
    /// branch per window, none per point).
    #[inline]
    pub fn iter_win(&self, q: usize, mut f: impl FnMut(i32, i32)) {
        if q == self.omni() {
            return iter_omni(&mut f);
        }
        let p = self.plans[q];
        dispatch(p.kind, &self.points[p.start as usize..p.end as usize], &mut f);
    }

    /// Visit every relative coordinate (x, y) of S1 for all window
    #[inline]
    pub fn iter_all(&self, mut f: impl FnMut(i32, i32)) {
        for i in 0..self.num_windows() {
            self.iter_win(i, &mut f);
        }
    }

    /// Visit every relative coordinate (x, y) of S1 for window q, handing
    /// `f` the accumulator `res[q]`.
    #[inline]
    pub fn iter_win_idx<T, const SIZE: usize>(&self, q: usize, res: &mut [T; SIZE], mut f: impl FnMut(i32, i32, &mut T)) {
        let acc = &mut res[q];
        self.iter_win(q, |x, y| f(x, y, acc));
    }

    #[inline]
    pub fn iter_works<T, const SIZE: usize>(&self, res: &mut [T; SIZE], mut f: impl FnMut(i32, i32, &mut T)) {
        for i in 0..self.num_windows() {
            self.iter_win_idx(i, res, &mut f);
        }
    }

    /// Sum of `img` over window $q$ centred at column `i`, row `j`:
    ///
    /// $$\Sigma\_q(i, j) = \sum\_{(\Delta x, \Delta y) \in S\_1(\theta\_q)} \mathrm{img}(j + \Delta y,\ i + \Delta x)$$
    ///
    /// with the same [`iter_win`](Self::iter_win) walk as every other window loop, and **no
    /// bounds check per point**: each sample is read with `uget`. `A` is the pixel type,
    /// e.g. $e^{j\psi} \in \mathbb{C}\_{64}$ or $\psi \in \mathbb{R}$.
    ///
    /// # Safety
    ///
    /// The whole $N \times N$ window must lie inside `img` (rows $\times$ cols):
    /// $e \le i \lt  \text{cols} - e$ and $e \le j \lt  \text{rows} - e$, $e = \lfloor N/2 \rfloor$.
    /// This holds for every interior centre visited by `sar_filter`.
    #[inline(always)]
    pub unsafe fn sum_at_unchecked<A, S>(&self, q: usize, img: &ArrayBase<S, Ix2>, i: usize, j: usize) -> A
    where
        A: Copy + Zero + AddAssign,
        S: Data<Elem = A>,
    {
        debug_assert!(Self::fits(img.dim(), i, j), "window centred at ({i}, {j}) leaves the image");
        let mut acc = A::zero();
        self.iter_win(q, |dx, dy| {
            let (px, py) = (i.wrapping_add_signed(dx as isize), j.wrapping_add_signed(dy as isize));
            // SAFETY: $\vert \Delta x \vert, \vert \Delta y \vert \le e$ and the caller guarantees the window fits.
            acc += unsafe { *img.uget((py, px)) };
        });
        acc
    }

    /// Whether the $N \times N$ window centred at column `i`, row `j` lies inside an image of
    /// shape `(rows, cols)`.
    #[inline(always)]
    pub const fn fits((rows, cols): (usize, usize), i: usize, j: usize) -> bool {
        let e = N / 2;
        i >= e && j >= e && i + e < cols && j + e < rows
    }

    /// Mean of `img` over window $q$ centred at column `i`, row `j` (eq. 3 of the paper):
    ///
    /// $$\overline{\psi\_z} = \frac{1}{\vert S\_1 \vert} \sum\_{(x, y) \in S\_1} \psi\_z(i + x,\ j + y)$$
    ///
    /// The window is checked **once** to fit the image, then summed with
    /// [`sum_at_unchecked`](Self::sum_at_unchecked).
    ///
    /// # Panics
    ///
    /// If the window does not fit the image (see [`fits`](Self::fits)).
    #[inline]
    pub fn mean_at<A, S>(&self, q: usize, img: &ArrayBase<S, Ix2>, i: usize, j: usize) -> A
    where
        A: Copy + Zero + AddAssign + Div<f64, Output = A>,
        S: Data<Elem = A>,
    {
        assert!(Self::fits(img.dim(), i, j), "window centred at ({i}, {j}) leaves the {:?} image", img.dim());
        // SAFETY: checked just above.
        unsafe { self.sum_at_unchecked(q, img, i, j) / self.len(q) as f64 }
    }
}

/// Walk of the omnidirectional window $\Omega = [-2, 2]^2$, row-major. Both bounds are
/// constants, so the compiler fully unrolls the $25$ calls.
#[inline(always)]
pub(crate) fn iter_omni(f: &mut impl FnMut(i32, i32)) {
    for dy in -OMNI_HALF..=OMNI_HALF {
        for dx in -OMNI_HALF..=OMNI_HALF {
            f(dx, dy);
        }
    }
}

/// Build a `MaskList` (with its `PreMask`) entirely at compile time ($N$ odd, $w$ = strip width).
/// $N$ and $w$ must be const expressions; $N \times N$ is the sliding window, $11 \times 11$
/// by default in Lee 2020.
///
/// `mask_list!(n, w)` uses [`PRE_THICKNESS`](crate::model::vieira::PRE_THICKNESS) for the
/// premask stroke, `mask_list!(n, w, t)` sets it explicitly.
/// Paths are absolute (`$crate::…`), so no `use` is needed at the call site.
#[macro_export]
macro_rules! mask_list {
    ($n:expr, $w:expr) => {
        $crate::mask_list!($n, $w, $crate::model::vieira::PRE_THICKNESS)
    };
    ($n:expr, $w:expr, $t:expr) => {{
        use $crate::model::vieira as __v;
        const P: usize = __v::total_points::<{ $n }>($w);
        const M: usize = __v::geometry::total_windows($n);
        const PTS: [__v::Point<i8>; P] = __v::build_points::<{ $n }, P>($w);
        const PLANS: [__v::Plan; M] = __v::build_plans::<{ $n }, M>($w);
        const CCK: [f64; __v::cck_len($n)] = __v::cck_table::<{ __v::cck_len($n) }>();
        const IDW: [f64; __v::cck_len($n)] = __v::idw_table::<{ __v::cck_len($n) }>();
        const PP: usize = __v::total_pre_count::<{ $n }>($t);
        const PRE_PTS: [__v::Point<i8>; PP] = __v::build_pre_points::<{ $n }, PP>($t);
        const U: usize = __v::total_atom_count::<{ $n }>($t);
        const ATOMS: ([__v::Point<i8>; U], [u16; 33]) = __v::build_atoms::<{ $n }, U>($t);
        __v::MaskList::<{ $n }, PP>::new(&PTS, &PLANS, &CCK, &IDW, __v::PreMask::new(&PRE_PTS, &ATOMS.0, &ATOMS.1))
    }};
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::f64::consts::PI;

    /// Brute force $S\_1(\theta\_q)$ straight from the definition.
    fn direct<const N: usize>(q: usize, w: f64) -> Vec<(i32, i32)> {
        let t = (q as f64) * PI / (total_windows(N) as f64);
        let (s, c) = (crate::util::sin(t), crate::util::cos(t));
        let e = (N / 2) as i32;
        let mut v = Vec::new();
        for x in -e..=e {
            for y in -e..=e {
                if in_strip(x, y, s, c, w) {
                    v.push((x, y));
                }
            }
        }
        v.sort();
        v
    }

    fn derived<const N: usize, const PP: usize>(mask_lst: &MaskList<N, PP>, q: usize) -> Vec<(i32, i32)> {
        let mut v = Vec::new();
        mask_lst.iter_win(q, |x, y| v.push((x, y)));
        v.sort();
        v
    }

    macro_rules! check {
        ($n:expr, $w:expr) => {{
            let mask_lst = mask_list!($n, $w);
            for q in 0..mask_lst.num_windows() {
                let d = derived(&mask_lst, q);
                assert_eq!(d, direct::<{ $n }>(q, $w), "N={} w={} q={}", $n, $w, q);
                assert_eq!(mask_lst.len(q), d.len());
            }
        }};
    }

    #[test]
    fn symmetry_matches_brute_force() {
        check!(5, 1.0);
        check!(9, 3.0);
        check!(11, 3.0);
        check!(11, 1.5);
        check!(21, 3.0);
    }
}
