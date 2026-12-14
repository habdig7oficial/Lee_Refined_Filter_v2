//! Implements the algorithm imporvement of [ (Vieira et al., 2026) ](https://doi.org/10.5281/zenodo.22985225)
//! Directional strip masks for the refined Lee filter, built at compile time
//! and stored using $D_4$ symmetry
//!
//! $S_1 =$ { $(x, y) \in \mathbb{Z}^2 \vert x \sin \theta - y \cos \theta \vert$ }
//!
//! Symmetries used ($N$ odd, so the window is centred on the origin):
//!   * 180° rotation $(x,y)$ $\xrightarrow{}$ $(-x,-y)$: every strip is point-symmetric, so only
//!     one half-plane of points is stored; the other half is -p. The origin is
//!     stored once, as the first point of every stored mask.
//!   * reflection $y = x, (x,y)$ $\xrightarrow{}$ $(y,x)$: maps   $\theta\xrightarrow{}$  $\frac{\pi}{2 - \theta}$, so only $\theta$ in [0, $\frac\pi4$]
//!     is stored (q = 0..=$\frac{(N-1)}{2}$).
//!   * 90° rotation $(x,y) \xrightarrow{} (-y,x)$: maps $\theta\xrightarrow{}$ $\theta + \frac\pi2$, i.e. q  $\xrightarrow{}  q + (N-1)$.
//!
//! The `PreMask` (4 coarse windows used to find the sector of the fringe
//! direction before the 20-window refinement) uses the very same compression:
//! a single stored base window (octant 0..$\frac\pi4$), reflected / rotated into the
//! other three, each one point-symmetrised.
//!
//! Iteration order: every `iter_win` first visits all stored points `p`
//! (transformed), then all `-p` (reverse order, so rows keep ascending). Stored
//! points are generated row-major (y outer, x inner).
//!
//! Needs Rust Nightly (floating point and generics in `const fn`).

use core::f64::consts::PI;
use num_complex::Complex64;
use ndarray::{s, Array2, ArrayBase, ArrayView2, Data, Ix2};
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use crate::Cancelled;
#[cfg(feature = "progress")]
use crate::progress::Stats;
#[cfg(feature = "progress")]
use std::{sync::{Mutex, atomic::{AtomicUsize, Ordering}}, time::{Duration, Instant}};
use std::ops::{Deref};


pub mod geometry;
use geometry::*;

/// alias to $(T, T)$
pub type Point<T> = (T, T);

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

/// Which D4 element rebuilds a window from its stored mask.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Id,
    /// (x,y) -> (y,x)
    Reflect,
    /// (x,y) -> (-y,x)
    Rotate,
    /// reflection, then rotation: (x,y) -> (-x,y)
    ReflectRotate,
}

/// Everything `iter_win` needs for one window, resolved at compile time.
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

/// Implements the $C_{ck}$ equation of [(Lee at al., 2020)](https://ieeexplore.ieee.org/document/8906002)
///
/// Further described in: Enhanced Interferometric Phase Noise Filtering of the Refined InSAR Filter
///
/// $C_{ck} = 1 / \sqrt{(c_x - k_x)^2 + (c_y - k_y)^2}$
///
/// $C_{ck}$ depends only on $r^2 = \Delta x^2 + \Delta y^2$ (it is invariant under the
/// whole $D_4$ group and more), so instead of the $N \times N$ matrix a radial table
/// $T[r^2] = 1/\sqrt{r^2}$, $r^2 \in [0, 2e^2]$, $e = \lfloor N/2 \rfloor$, is stored.
/// Lookup is $T[\Delta x^2 + \Delta y^2]$: no centre offset, no $|\cdot|$, no branches.
///
/// For $N = 11$: $2 \cdot 25 + 1 = 51$ entries instead of $121$.
/// $T[0] = +\infty$ (centre pixel), as in the original matrix.
pub const fn cck_len(n: usize) -> usize {
    let e = n / 2;
    2 * e * e + 1
}

/// Builds the radial table $T[r^2] = \frac{1}{\sqrt{r^2}}$ of length $R = $ [`cck_len`]$(N)$.
pub const fn cck_table<const R: usize>() -> [f64; R] {
    let mut t = [0.0; R];
    let mut r2 = 0;
    while r2 < R {
        t[r2] = 1.0 / crate::util::sqrt(r2 as f64);
        r2 += 1;
    }
    t
}

// ---------------------------------------------------------------------------
// PreMask geometry: stroked right triangle (port of min.py), const-friendly
// ---------------------------------------------------------------------------
//
// Base window (q = 0): triangle (0,0) - (L,0) - (L,L) with L = N/2 (e.g. 5.5
// for N = 11, i.e. it reaches the window border), plus an outward stroke of
// the given thickness. Lattice points are the integer pixel centres, origin =
// centre pixel. This is the octant θ ∈ [0, π/4]; the point-symmetrised set
// (wedge ∪ -wedge) is the "bow-tie" used as a coarse directional window.
//
// A single leg length is used (not leg_x / leg_y) because the y=x reflection
// that generates q = 1 and 3 only maps the base window onto a valid
// triangle when both legs are equal.

/// Default stroke thickness of the premask (value used in min.py).
pub const PRE_THICKNESS: f64 = 1.0;

/// Number of coarse directional windows.
pub const PRE_WINDOWS: usize = 4;

const fn fmin(a: f64, b: f64) -> f64 { if a < b { a } else { b } }
const fn fmax(a: f64, b: f64) -> f64 { if a > b { a } else { b } }
const fn fabs(a: f64) -> f64 { if a < 0.0 { -a } else { a } }

const fn orient(px: f64, py: f64, ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    (px - bx) * (ay - by) - (ax - bx) * (py - by)
}

/// Point-in-triangle test, accepts either winding (same rule as min.py).
const fn in_tri(px: f64, py: f64, v0: Point<f64>, v1: Point<f64>, v2: Point<f64>) -> bool {
    const EPS: f64 = 1e-9;
    let d0 = orient(px, py, v0.0, v0.1, v1.0, v1.1);
    let d1 = orient(px, py, v1.0, v1.1, v2.0, v2.1);
    let d2 = orient(px, py, v2.0, v2.1, v0.0, v0.1);
    let lo = fmin(d0, fmin(d1, d2));
    let hi = fmax(d0, fmax(d1, d2));
    !(lo < -EPS && hi > EPS)
}

/// Outward stroke: one mitred quad per triangle edge.
const fn stroke_quads(v: [Point<f64>; 3], t: f64) -> [[Point<f64>; 4]; 3] {
    let cx = (v[0].0 + v[1].0 + v[2].0) / 3.0;
    let cy = (v[0].1 + v[1].1 + v[2].1) / 3.0;

    let mut dirs = [(0.0, 0.0); 3];
    let mut normals = [(0.0, 0.0); 3];
    let mut i = 0;
    while i < 3 {
        let (ax, ay) = v[i];
        let (bx, by) = v[(i + 1) % 3];
        let (dx, dy) = (bx - ax, by - ay);
        let len = crate::util::sqrt(dx * dx + dy * dy);
        let (tx, ty) = (dx / len, dy / len);
        dirs[i] = (tx, ty);
        let (mx, my) = (0.5 * (ax + bx), 0.5 * (ay + by));
        let (mut nx, mut ny) = (ty, -tx);
        if nx * (mx - cx) + ny * (my - cy) < 0.0 {
            nx = -nx;
            ny = -ny;
        }
        normals[i] = (nx, ny);
        i += 1;
    }

    let mut corners = [(0.0, 0.0); 3];
    i = 0;
    while i < 3 {
        let (vx, vy) = v[i];
        let p = (i + 2) % 3;
        let (pnx, pny) = normals[p];
        let (pdx, pdy) = dirs[p];
        let (cnx, cny) = normals[i];
        let (cdx, cdy) = dirs[i];
        let (pax, pay) = (vx + t * pnx, vy + t * pny);
        let (pbx, pby) = (vx + t * cnx, vy + t * cny);
        let denom = pdx * cdy - pdy * cdx;
        corners[i] = if fabs(denom) < 1e-9 {
            (0.5 * (pax + pbx), 0.5 * (pay + pby))
        } else {
            let s = ((pbx - pax) * cdy - (pby - pay) * cdx) / denom;
            (pax + s * pdx, pay + s * pdy)
        };
        i += 1;
    }

    let mut quads = [[(0.0, 0.0); 4]; 3];
    i = 0;
    while i < 3 {
        quads[i] = [v[i], v[(i + 1) % 3], corners[(i + 1) % 3], corners[i]];
        i += 1;
    }
    quads
}

/// Triangle + stroke membership for the base window (octant 0).
const fn in_pre_base(x: i32, y: i32, verts: [Point<f64>; 3], quads: [[Point<f64>; 4]; 3], t: f64) -> bool {
    let (px, py) = (x as f64, y as f64);
    if in_tri(px, py, verts[0], verts[1], verts[2]) {
        return true;
    }
    if t > 0.0 {
        let mut i = 0;
        while i < 3 {
            let q = quads[i];
            if in_tri(px, py, q[0], q[1], q[2]) || in_tri(px, py, q[0], q[2], q[3]) {
                return true;
            }
            i += 1;
        }
    }
    false
}

/// Base triangle for window size `n`: legs reach the window border.
const fn pre_verts(n: usize) -> [Point<f64>; 3] {
    let l = (n as f64) / 2.0;
    [(0.0, 0.0), (l, 0.0), (l, l)]
}

/// Point-symmetrised membership (wedge ∪ -wedge), so the 180° trick is exact.
const fn in_pre(x: i32, y: i32, verts: [Point<f64>; 3], quads: [[Point<f64>; 4]; 3], t: f64) -> bool {
    in_pre_base(x, y, verts, quads, t) || in_pre_base(-x, -y, verts, quads, t)
}

/// Pass 1: number of stored premask points: the origin + the half-plane,
/// clipped to $N \times N$.
pub const fn total_pre_count<const N: usize>(t: f64) -> usize {
    assert!(t >= 0.0, "premask thickness must be >= 0");
    let _ = stored_masks(N); // validates N
    let e = half_extent::<N>();
    let verts = pre_verts(N);
    let quads = stroke_quads(verts, t);
    let mut count = 1; // origin
    let mut y = -e;
    while y <= e {
        let mut x = -e;
        while x <= e {
            if is_half(x, y) && in_pre(x, y, verts, quads, t) {
                count += 1;
            }
            x += 1;
        }
        y += 1;
    }
    count
}

/// Pass 2: fill the exactly-sized premask point array (origin first, then row-major).
pub const fn build_pre_points<const N: usize, const PP: usize>(t: f64) -> [Point<i8>; PP] {
    let e = half_extent::<N>();
    let verts = pre_verts(N);
    let quads = stroke_quads(verts, t);
    let mut out = [(0i8, 0i8); PP];
    let mut k = 1; // out[0] is the origin
    let mut y = -e;
    while y <= e {
        let mut x = -e;
        while x <= e {
            if is_half(x, y) && in_pre(x, y, verts, quads, t) {
                assert!(k < PP, "PP is smaller than the number of premask points");
                out[k] = (x as i8, y as i8);
                k += 1;
            }
            x += 1;
        }
        y += 1;
    }
    assert!(k == PP, "PP does not match the number of premask points");
    out
}

// ---------------------------------------------------------------------------
// Runtime side: shared D4 walk (no per-point branches)
// ---------------------------------------------------------------------------

#[inline(always)]
fn tf<const REFLECT: bool, const ROTATE: bool>(px: i8, py: i8) -> (i32, i32) {
    let (mut x, mut y) = (px as i32, py as i32);
    if REFLECT {
        core::mem::swap(&mut x, &mut y); // reflection y = x
    }
    if ROTATE {
        (x, y) = (-y, x); // 90° rotation
    }
    (x, y)
}

/// `pts[0]` must be the origin. Pass 1: every point. Pass 2: the 180° images
/// of every point except the origin, in reverse so rows keep ascending.
#[inline(always)]
fn walk<const REFLECT: bool, const ROTATE: bool>(pts: &[Point<i8>], f: &mut impl FnMut(i32, i32)) {
    for &(px, py) in pts {
        let (x, y) = tf::<REFLECT, ROTATE>(px, py);
        f(x, y);
    }
    for &(px, py) in pts[1..].iter().rev() {
        let (x, y) = tf::<REFLECT, ROTATE>(px, py);
        f(-x, -y); // 180° rotation (other half-plane)
    }
}

#[inline(always)]
fn dispatch(kind: Kind, pts: &[Point<i8>], f: &mut impl FnMut(i32, i32)) {
    match kind {
        Kind::Id => walk::<false, false>(pts, f),
        Kind::Reflect => walk::<true, false>(pts, f),
        Kind::Rotate => walk::<false, true>(pts, f),
        Kind::ReflectRotate => walk::<true, true>(pts, f),
    }
}

// ---------------------------------------------------------------------------
// Runtime side: PreMask
// ---------------------------------------------------------------------------

/// Result of [`PreMask::narrow_down`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Narrowed {
    /// Winning premask window / sector, 0..4.
    pub sector: usize,
    /// Representative fine window (centre of the sector): the initial window angle.
    pub window: usize,
    /// $\vert \langle e^{j\psi_z} \rangle \vert_{max}$, 0 if no sample was valid.
    pub magnitude: f64,
}

/// 4 coarse directional windows, compressed with the same D4 logic as `MaskList`.
///
/// Window q covers fringe directions θ ∈ [q·π/4, (q+1)·π/4] (mod π):
///   * q = 0: base                       (octant 0°..45°)
///   * q = 1: reflection y = x           (45°..90°)
///   * q = 2: 90° rotation               (90°..135°)
///   * q = 3: reflection, then rotation  (135°..180°)
/// Each window is wedge ∪ -wedge (180° rotation).
///
/// `PP` (stored points, origin included) is a const parameter, so every
/// window has a compile-time trip count.
#[derive(Clone, Copy)]
pub struct PreMask<const N: usize, const PP: usize> {
    points: &'static [Point<i8>; PP],
}

const fn pre_kind(q: usize) -> Kind {
    match q {
        0 => Kind::Id,
        1 => Kind::Reflect,
        2 => Kind::Rotate,
        3 => Kind::ReflectRotate,
        _ => panic!("premask index out of range"),
    }
}

impl<const N: usize, const PP: usize> PreMask<N, PP> {
    pub const fn new(points: &'static [Point<i8>; PP]) -> Self {
        Self { points }
    }

    pub const fn num_windows(&self) -> usize {
        PRE_WINDOWS
    }

    /// Bytes of point storage actually kept in memory.
    pub const fn stored_bytes(&self) -> usize {
        PP * core::mem::size_of::<Point<i8>>()
    }

    /// Size of every window (origin + both halves).
    pub const fn len(&self, q: usize) -> usize {
        let _ = pre_kind(q);
        2 * PP - 1
    }

    /// Visit every relative coordinate (x, y) of premask window q.
    #[inline]
    pub fn iter_win(&self, q: usize, mut f: impl FnMut(i32, i32)) {
        dispatch(pre_kind(q), self.points, &mut f);
    }

    /// Visit every coordinate of all 4 premask windows.
    #[inline]
    pub fn iter_all(&self, mut f: impl FnMut(i32, i32)) {
        for q in 0..PRE_WINDOWS {
            self.iter_win(q, &mut f);
        }
    }

    // ---- link to the m = 2(N-1) fine windows --------------------------

    /// Fine windows per sector: m/4 = (N-1)/2.
    pub const fn windows_per_sector(&self) -> usize {
        (N - 1) / 2
    }

    /// First fine window of sector `s`.
    pub const fn sector_start(&self, s: usize) -> usize {
        assert!(s < PRE_WINDOWS, "sector out of range");
        s * self.windows_per_sector()
    }

    /// Number of candidate fine windows in a sector (both borders included): m/4 + 1.
    pub const fn sector_len(&self) -> usize {
        self.windows_per_sector() + 1
    }

    /// Candidate fine window `i` (0..sector_len) of sector `s`; wraps mod m ($\theta$ is mod $\pi$).
    pub const fn sector_window(&self, s: usize, i: usize) -> usize {
        assert!(i < self.sector_len(), "candidate index out of range");
        (self.sector_start(s) + i) % total_windows(N)
    }

    /// Fine window closest to the centre of sector `s` (ties round up).
    pub const fn sector_center_window(&self, s: usize) -> usize {
        (self.sector_start(s) + (self.windows_per_sector() + 1) / 2) % total_windows(N)
    }

    /// Primary sector of fine window q (border windows go to the sector they start).
    pub const fn sector_of(&self, q: usize) -> usize {
        assert!(q < total_windows(N), "window index out of range");
        q / self.windows_per_sector()
    }

    /// Whether fine window q is a candidate of sector s (border windows belong to two sectors).
    pub const fn sector_contains(&self, s: usize, q: usize) -> bool {
        let m = total_windows(N);
        (q + m - self.sector_start(s)) % m <= self.windows_per_sector()
    }

    /// Visit the candidate fine windows of sector `s`.
    #[inline]
    pub fn iter_sector(&self, s: usize, mut f: impl FnMut(usize)) {
        for i in 0..self.sector_len() {
            f(self.sector_window(s, i));
        }
    }

    // ---- coarse selection (Lee et al., 2020, Sec. III) ----------------

    /// For each premask window, averages the samples returned by
    /// `get(dx, dy)` (relative to the centre pixel, `None` = outside the
    /// image) and keeps the window with the largest
    /// $\vert \langle e^{j\psi_z} \rangle \vert$.
    /// On ties the lowest window wins.
    pub fn narrow_down_with(&self, mut get: impl FnMut(i32, i32) -> Option<Complex64>) -> Narrowed {
        let (mut best_q, mut best) = (0usize, -1.0f64); // best = |mean|^2
        for q in 0..PRE_WINDOWS {
            let (mut sum, mut cnt) = (Complex64::new(0.0, 0.0), 0u32);
            self.iter_win(q, |dx, dy| {
                if let Some(v) = get(dx, dy) {
                    sum += v;
                    cnt += 1;
                }
            });
            if cnt > 0 {
                let n = cnt as f64;
                let m2 = sum.norm_sqr() / (n * n);
                if m2 > best {
                    best = m2;
                    best_q = q;
                }
            }
        }
        Narrowed {
            sector: best_q,
            window: self.sector_center_window(best_q),
            magnitude: if best > 0.0 { best.sqrt() } else { 0.0 },
        }
    }

    /// [`narrow_down_with`](Self::narrow_down_with) on an image of
    /// $e^{j\psi_z}$ centred at column `i`, row `j`. Pixels outside the image
    /// are skipped and each mean uses its number of valid samples.
    pub fn narrow_down<S: Data<Elem = Complex64>>(
        &self,
        z: &ArrayBase<S, Ix2>,
        i: usize,
        j: usize,
    ) -> Narrowed {
        self.narrow_down_with(|dx, dy| {
            let px = i.checked_add_signed(dx as isize)?;
            let py = j.checked_add_signed(dy as isize)?;
            z.get((py, px)).copied()
        })
    }

    // ---- whole image -------------------------------------------------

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
    /// The output is split into tiles of $b_h \times b_w$ = `block` centres, processed
    /// independently by the rayon pool. A tile only reads the
    /// $(b_h + 2e) \times (b_w + 2e)$ input patch around it
    /// ($16 (b_h + 2e)(b_w + 2e)$ bytes of `Complex64`, $\approx 50$ KiB for $32 \times 64$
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

// ---------------------------------------------------------------------------
// Runtime side: tiny, cache-friendly window list + D4 reconstruction
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub struct MaskList<const N: usize, const PP: usize> {
    points: &'static [Point<i8>],
    plans: &'static [Plan],
    /// Radial $C_{ck}$ table, see [`cck_table`]; read it with [`MaskList::cck`].
    cck: &'static [f64],
    /// 4 coarse windows that pick the sector; see `PreMask`.
    pub pre: PreMask<N, PP>,
}

impl<const N: usize, const PP: usize> MaskList<N, PP> {
    pub const fn new(
        points: &'static [Point<i8>],
        plans: &'static [Plan],
        cck: &'static [f64],
        pre: PreMask<N, PP>,
    ) -> Self {
        assert!(cck.len() == cck_len(N), "cck table must have 2e^2 + 1 entries");
        Self { points, plans, cck, pre }
    }

    /// $C_{ck}(\Delta x, \Delta y) = \frac{1}{\sqrt{\Delta x^2 + \Delta y^2}}$ for an offset
    /// inside the $N \times N$ window (e.g. the ones given by `iter_win`).
    #[inline(always)]
    pub fn cck(&self, dx: i32, dy: i32) -> f64 {
        self.cck[(dx * dx + dy * dy) as usize]
    }

    /// The radial table $T[r^2]$ itself.
    pub const fn cck_table(&self) -> &'static [f64] {
        self.cck
    }

    /// m = 2(N-1) directional windows, q = 0..m.
    pub const fn num_windows(&self) -> usize {
        total_windows(N)
    }

    /// Angle of window $q$: $\theta_q = \frac{q\pi}{m}$.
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

    /// |S1| for window q (origin + both halves).
    pub const fn len(&self, q: usize) -> usize {
        let p = self.plans[q];
        2 * (p.end - p.start) as usize - 1
    }

    /// Visit every relative coordinate (x, y) of S1 for window q.
    #[inline]
    pub fn iter_win(&self, q: usize, mut f: impl FnMut(i32, i32)) {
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

    /// Mean of `img` over S1 centred at column `i`, row `j` (eq. 3 of the paper).
    /// Points falling outside the image are skipped and the mean uses the
    /// number of valid samples.
    pub fn mean_at(
        &self,
        q: usize,
        img: &[f64],
        width: usize,
        height: usize,
        i: usize,
        j: usize,
    ) -> f64 {
        let (mut sum, mut cnt) = (0.0, 0usize);
        self.iter_win(q, |dx, dy| {
            // $(p_x, p_y) = (i + \Delta x,\ j + \Delta y) \in [0, W) \times [0, H)$
            if let (Some(px), Some(py)) = (i.checked_add_signed(dx as isize), j.checked_add_signed(dy as isize))
                && px < width && py < height
            {
                sum += img[py * width + px];
                cnt += 1;
            }
        });
        sum / cnt as f64
    }
}

/// Build a `MaskList` (with its `PreMask`) entirely at compile time (N odd, w = strip width).
/// N and w must be const expressions.
/// Size of the $N \times N$ Sliding window. In Lee 2020 the default size is $11 \times 11$
///
/// `mask_list!(n, w)` uses `PRE_THICKNESS` for the premask stroke,
/// `mask_list!(n, w, t)` sets it explicitly.
#[macro_export]
macro_rules! mask_list {
    ($n:expr, $w:expr) => {
        mask_list!($n, $w, PRE_THICKNESS)
    };
    ($n:expr, $w:expr, $t:expr) => {{
        const P: usize = total_points::<{ $n }>($w);
        const M: usize = total_windows($n);
        const PTS: [Point<i8>; P] = build_points::<{ $n }, P>($w);
        const PLANS: [Plan; M] = build_plans::<{ $n }, M>($w);
        const CCK: [f64; cck_len($n)] = cck_table::<{ cck_len($n) }>();
        const PP: usize = total_pre_count::<{ $n }>($t);
        const PRE_PTS: [Point<i8>; PP] = build_pre_points::<{ $n }, PP>($t);
        MaskList::<{ $n }, PP>::new(&PTS, &PLANS, &CCK, PreMask::new(&PRE_PTS))
    }};
}

// ---------------------------------------------------------------------------

/// Stores the all data to make a window 
/// 
/// dim is the $N\timesN$ dimension
/// w is the thickness
/// w is the mask structure itself
pub struct Window<const N: usize, const PP: usize> {
    dim: usize,
    w: f64,
    mask: MaskList<N, PP>
}

impl<const N: usize, const PP: usize> Window<N, PP> {
    pub const fn new(w: f64, mask: MaskList<N, PP>) -> Self {
        Self {
            dim: N,
            w,
            mask
        } 
    }
    pub const fn dim(&self) -> usize { self.dim }
    pub const fn w(&self) -> f64 { self.w }

    pub const fn num_windows(&self) -> usize {
        self.mask.num_windows()
    }
}  

// Dereferences the Window<N, PP> structure into a MaskList<N, PP>, this enables internal acess to MaskList methods 
impl<const N: usize, const PP: usize> Deref for Window<N, PP> {
    type Target = MaskList<N, PP>;

    fn deref(&self) -> &Self::Target {
        &self.mask
    }
}

/// Makes a new Window mask
#[macro_export]
macro_rules! make_window {
    ($n: expr, $w: expr) => {
        Window::new($w, mask_list!($n, $w))
    };
    ($n: expr, $w: expr, $t: expr) => {
        Window::new($w, mask_list!($n, $w, $t))
    };
}

/// Premask points (origin included) of the predefined $11\times11$ window.
pub const PRE_POINTS_11X11: usize = total_pre_count::<11>(PRE_THICKNESS);
/// Premask points (origin included) of the predefined $9\times9$ window.
pub const PRE_POINTS_9X9: usize = total_pre_count::<9>(PRE_THICKNESS);

/// Predefined $11\times11$ window
///
/// # $11 \times 11$ Windows 
/// ![# $11 \times 11$](https://habdig7oficial.github.io/Lee_Refined_Filter_v2/window11x11.png)
/// # $11 \times 11$ Pre Windows
/// ![# $11 \times 11$](https://habdig7oficial.github.io/Lee_Refined_Filter_v2/window11x11_pre.png)
pub const WINDOW11X11: Window<11, PRE_POINTS_11X11> = make_window!(11, 3.0);
/// Predefined $9\times9$ window
///
/// # $9 \times 9$ Windows 
/// ![# $9 \times 9$](https://habdig7oficial.github.io/Lee_Refined_Filter_v2/window9x9.png)
/// # $9 \times 9$ Pre Windows
/// ![# 9 \times 9$](https://habdig7oficial.github.io/Lee_Refined_Filter_v2/window9x9_pre.png)
pub const WINDOW9X9: Window<9, PRE_POINTS_9X9> = make_window!(9, 3.0);

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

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

    #[test]
    fn cck_table_matches_matrix() {
        let m = mask_list!(11, 3.0);
        assert_eq!(m.cck_table().len(), 51);
        for dy in -5i32..=5 {
            for dx in -5i32..=5 {
                // same formula as the old $N \times N$ `cck_matrix`
                let (x, y) = (dx as f64, dy as f64);
                let want = 1.0 / crate::util::sqrt(x * x + y * y);
                assert_eq!(m.cck(dx, dy), want, "dx={dx} dy={dy}");
            }
        }
    }

    // ---- PreMask ------------------------------------------------------

    /// Brute force: build the triangle of window q explicitly (no D4 tricks),
    /// stroke it, and symmetrise by 180°.
    fn direct_pre<const N: usize>(q: usize, t: f64) -> Vec<(i32, i32)> {
        let l = N as f64 / 2.0;
        let verts = match q {
            0 => [(0.0, 0.0), (l, 0.0), (l, l)],
            1 => [(0.0, 0.0), (0.0, l), (l, l)],
            2 => [(0.0, 0.0), (0.0, l), (-l, l)],
            _ => [(0.0, 0.0), (-l, 0.0), (-l, l)],
        };
        let quads = stroke_quads(verts, t);
        let hit = |x: i32, y: i32| {
            let (px, py) = (x as f64, y as f64);
            in_tri(px, py, verts[0], verts[1], verts[2])
                || (t > 0.0
                    && quads.iter().any(|qd| {
                        in_tri(px, py, qd[0], qd[1], qd[2]) || in_tri(px, py, qd[0], qd[2], qd[3])
                    }))
        };
        let e = (N / 2) as i32;
        let mut v = Vec::new();
        for x in -e..=e {
            for y in -e..=e {
                if hit(x, y) || hit(-x, -y) {
                    v.push((x, y));
                }
            }
        }
        v.sort();
        v
    }

    macro_rules! check_pre {
        ($n:expr, $w:expr, $t:expr) => {{
            let m = mask_list!($n, $w, $t);
            for q in 0..PRE_WINDOWS {
                let mut d = Vec::new();
                m.pre.iter_win(q, |x, y| d.push((x, y)));
                d.sort();
                assert_eq!(d, direct_pre::<{ $n }>(q, $t), "N={} t={} q={}", $n, $t, q);
                assert_eq!(m.pre.len(q), d.len());
            }
        }};
    }

    #[test]
    fn premask_matches_brute_force() {
        check_pre!(11, 3.0, 1.0);
        check_pre!(11, 3.0, 0.0);
        check_pre!(9, 3.0, 1.0);
        check_pre!(21, 3.0, 2.0);
    }

    #[test]
    fn premask_sectors_cover_fine_windows() {
        let m = mask_list!(11, 3.0);
        let mm = m.num_windows();
        for q in 0..mm {
            let s = m.premask_of(q);
            assert!(m.pre.sector_contains(s, q));
            // angle of window q lies inside the angular range of its sector
            let th = m.angle(q);
            assert!(th >= s as f64 * PI / 4.0 - 1e-12 && th <= (s + 1) as f64 * PI / 4.0 + 1e-12);
        }
        for s in 0..PRE_WINDOWS {
            let mut got = Vec::new();
            m.pre.iter_sector(s, |q| got.push(q));
            assert_eq!(got.len(), m.pre.sector_len());
            assert!(got.iter().all(|&q| m.pre.sector_contains(s, q)));
            assert!(m.pre.sector_contains(s, m.pre.sector_center_window(s)));
        }
    }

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

    #[test]
    fn narrow_down_picks_the_coherent_sector() {
        let m = mask_list!(11, 3.0);
        let (c, size) = (10i32, 21usize);
        for target in 0..PRE_WINDOWS {
            // +1 on the target footprint, -1 everywhere else
            let mut z = Array2::from_elem((size, size), Complex64::new(-1.0, 0.0));
            m.pre.iter_win(target, |dx, dy| {
                z[((c + dy) as usize, (c + dx) as usize)] = Complex64::new(1.0, 0.0);
            });
            let r = m.pre.narrow_down(&z, c as usize, c as usize);
            assert_eq!(r.sector, target);
            assert!((r.magnitude - 1.0).abs() < 1e-12);
            assert!(m.pre.sector_contains(r.sector, r.window));
        }

        // image corner: out-of-image samples are skipped, no panic
        let z = Array2::from_elem((5, 5), Complex64::new(1.0, 0.0));
        let r = m.pre.narrow_down(&z, 0, 0);
        assert!((r.magnitude - 1.0).abs() < 1e-12);
    }
}