//! Implements the algorithm imporvement of [ (Vieira et al., 2026) ](https://doi.org/10.5281/zenodo.22985225)
//! Directional strip masks for the refined Lee filter, built at compile time
//! and stored using $D_4$ symmetry
//!
//! $S_1 =$ { $(x, y) \in \mathbb{Z}^2 \vert x \sin \theta - y \cos \theta \vert$ }
//!
//! Symmetries used ($N$ odd, so the window is centred on the origin):
//!   * 180° rotation $(x,y)$ $\xrightarrow{}$ $(-x,-y)$: every strip is point-symmetric, so only
//!     one half-plane of points is stored; the other half is -p. Origin is
//!     hard-coded.
//!   * reflection $y = x, (x,y)$ $\xrightarrow{}$ $(y,x)$: maps   $\theta\xrightarrow{}$  $\frac{\pi}{2 - \theta}$, so only $\theta$ in [0, $\frac\pi4$]
//!     is stored (q = 0..=$\frac{(N-1)}{2}$).
//!   * 90° rotation $(x,y) \xrightarrow{} (-y,x)$: maps $\theta\xrightarrow{}$ $\theta + \frac\pi2$, i.e. q  $\xrightarrow{}  q + (N-1)$.
//!
//! The `PreMask` (4 coarse windows used to find the sector of the fringe
//! direction before the 20-window refinement) uses the very same compression:
//! a single stored base window (octant 0..$\frac\pi4$), reflected / rotated into the
//! other three, each one point-symmetrised.
//!
//! Needs Rust Nightly (floating point and generics in `const fn`).

use core::f64::consts::PI;
use num_traits::Float;
use ndarray::{ArrayBase, Ix2, Data};
use std::ops::{Deref};



// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

/// total_windows $= m = 2 \cdot (N - 1)$
pub const fn total_windows(n: usize) -> usize {
    assert!(n >= 2, "N must be at least 2");
    2 * (n - 1)
}

/// Number of masks that must actually be stored: q = 0..=$\frac{(N-1)}{2} (0 \in [0, \frac\pi4])$.
pub const fn stored_masks(n: usize) -> usize {
    assert!(
        n >= 3 && n % 2 == 1 && n <= 255,
        "N must be odd and in 3..=255"
    );
    (n - 1) / 2 + 1
}

/// Window coordinates run over $-(\fracN2)..=(\fracN2)$.
const fn half_extent<const N: usize>() -> i32 {
    (N / 2) as i32
}

/// Angle of stored mask `idx`: idx * π / m.
const fn stored_angle(n: usize, idx: usize) -> f64 {
    (idx as f64) * PI / (total_windows(n) as f64)
}

/// Strip membership (small epsilon so boundary ties are kept consistently).
const fn in_strip(x: i32, y: i32, s: f64, c: f64, w: f64) -> bool {
    let d = (x as f64) * s - (y as f64) * c;
    let d = if d < 0.0 { -d } else { d };
    d <= w / 2.0 + 1e-9
}

/// One half-plane of \mathbb{Z}^2 \ {0}; the other half is the 180° rotation of it.
const fn is_half(x: i32, y: i32) -> bool {
    x > 0 || (x == 0 && y > 0)
}

// ---------------------------------------------------------------------------
// Compile-time passes
// ---------------------------------------------------------------------------

/// Half-plane point count (origin excluded) of stored mask `idx`.
const fn half_count<const N: usize>(idx: usize, w: f64) -> usize {
    let t = stored_angle(N, idx);
    let (s, c) = (crate::util::sin(t), crate::util::cos(t));
    let e = half_extent::<N>();
    let mut count = 0;
    let mut x = -e;
    while x <= e {
        let mut y = -e;
        while y <= e {
            if is_half(x, y) && in_strip(x, y, s, c, w) {
                count += 1;
            }
            y += 1;
        }
        x += 1;
    }
    count
}

/// Pass 1: total number of stored points (P).
pub const fn total_half_count<const N: usize>(w: f64) -> usize {
    let mut total = 0;
    let mut idx = 0;
    while idx < stored_masks(N) {
        total += half_count::<N>(idx, w);
        idx += 1;
    }
    total
}

/// Pass 2: start offset of each stored mask in the flat array (K = stored_masks + 1).
pub const fn build_offsets<const N: usize, const K: usize>(w: f64) -> [usize; K] {
    assert!(K == stored_masks(N) + 1, "K must equal stored_masks(N) + 1");
    let mut out = [0usize; K];
    let mut idx = 0;
    while idx < stored_masks(N) {
        out[idx + 1] = out[idx] + half_count::<N>(idx, w);
        idx += 1;
    }
    out
}

/// alias to $(T, T)$
pub type Point<T> = (T, T);

/// Pass 3: fill the flat, exactly-sized point array (P = total_half_count).
pub const fn build_points<const N: usize, const P: usize>(w: f64) -> [Point<i8>; P] {
    let e = half_extent::<N>();
    let mut out = [(0i8, 0i8); P];
    let mut k = 0;
    let mut idx = 0;
    while idx < stored_masks(N) {
        let t = stored_angle(N, idx);
        let (s, c) = (crate::util::sin(t), crate::util::cos(t));
        let mut x = -e;
        while x <= e {
            let mut y = -e;
            while y <= e {
                if is_half(x, y) && in_strip(x, y, s, c, w) {
                    assert!(k < P, "P is smaller than the number of points");
                    out[k] = (x as i8, y as i8);
                    k += 1;
                }
                y += 1;
            }
            x += 1;
        }
        idx += 1;
    }
    assert!(k == P, "P does not match the number of points");
    out
}


/// Implements the $C_{ck}$ equation of [(Lee at al., 2020)](https://ieeexplore.ieee.org/document/8906002)
///
/// Further described in: Enhanced Interferometric Phase Noise Filtering of the Refined InSAR Filter
///
/// $C_{ck} = 1 / \sqrt{(cx - kx)^2 + (cy - ky)^2}$
pub const fn cck_matrix<const SIZE : usize>() -> [[f64; SIZE]; SIZE] {
    let mut matrix : [[f64; SIZE]; SIZE] = [[0.0; SIZE]; SIZE];
    let center : isize = (SIZE / 2) as isize;

    let mut i = 0;
    while i < SIZE {
        let mut j = 0;
        while j < SIZE {
            let x = (center - i as isize) as f64;
            let y = (center - j as isize) as f64;
            matrix[i][j] = 1.0 / crate::util::sqrt(x * x + y * y);
            j += 1;
        }
        i += 1;
    }

    return matrix;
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

/// Pass 1: number of stored premask points (half-plane, origin excluded, clipped to $N \times N$).
pub const fn total_pre_count<const N: usize>(t: f64) -> usize {
    assert!(t >= 0.0, "premask thickness must be >= 0");
    let _ = stored_masks(N); // validates N
    let e = half_extent::<N>();
    let verts = pre_verts(N);
    let quads = stroke_quads(verts, t);
    let mut count = 0;
    let mut x = -e;
    while x <= e {
        let mut y = -e;
        while y <= e {
            if is_half(x, y) && in_pre(x, y, verts, quads, t) {
                count += 1;
            }
            y += 1;
        }
        x += 1;
    }
    count
}

/// Pass 2: fill the exactly-sized premask point array.
pub const fn build_pre_points<const N: usize, const P: usize>(t: f64) -> [Point<i8>; P] {
    let e = half_extent::<N>();
    let verts = pre_verts(N);
    let quads = stroke_quads(verts, t);
    let mut out = [(0i8, 0i8); P];
    let mut k = 0;
    let mut x = -e;
    while x <= e {
        let mut y = -e;
        while y <= e {
            if is_half(x, y) && in_pre(x, y, verts, quads, t) {
                assert!(k < P, "P is smaller than the number of premask points");
                out[k] = (x as i8, y as i8);
                k += 1;
            }
            y += 1;
        }
        x += 1;
    }
    assert!(k == P, "P does not match the number of premask points");
    out
}

// ---------------------------------------------------------------------------
// Runtime side: PreMask
// ---------------------------------------------------------------------------

/// 4 coarse directional windows, compressed with the same D4 logic as `MaskList`.
///
/// Window q covers fringe directions θ ∈ [q·π/4, (q+1)·π/4] (mod π):
///   * q = 0: base                       (octant 0°..45°)
///   * q = 1: reflection y = x           (45°..90°)
///   * q = 2: 90° rotation               (90°..135°)
///   * q = 3: reflection, then rotation  (135°..180°)
/// Each window is wedge ∪ -wedge (180° rotation).
#[derive(Clone, Copy)]
pub struct PreMask {
    n: usize,
    points: &'static [Point<i8>],
}

impl PreMask {
    pub const fn new(n: usize, points: &'static [Point<i8>]) -> Self {
        Self { n, points }
    }

    pub const fn num_windows(&self) -> usize {
        PRE_WINDOWS
    }

    /// Bytes of point storage actually kept in memory.
    pub const fn stored_bytes(&self) -> usize {
        self.points.len() * core::mem::size_of::<Point<i8>>()
    }

    /// (reflect, rotate) flags for window q.
    const fn resolve(&self, q: usize) -> (bool, bool) {
        assert!(q < PRE_WINDOWS, "premask index out of range");
        (q % 2 == 1, q >= 2)
    }

    /// Size of window q (origin + both halves).
    pub const fn len(&self, q: usize) -> usize {
        let _ = self.resolve(q);
        1 + 2 * self.points.len()
    }

    /// Visit every relative coordinate (x, y) of premask window q.
    #[inline]
    pub fn iter_win(&self, q: usize, mut f: impl FnMut(i32, i32)) {
        let (reflect, rotate) = self.resolve(q);
        f(0, 0);
        for &(px, py) in self.points {
            let (mut x, mut y) = (px as i32, py as i32);
            if reflect {
                core::mem::swap(&mut x, &mut y);
            }
            if rotate {
                (x, y) = (-y, x);
            }
            f(x, y);
            f(-x, -y);
        }
    }

    /// Visit every coordinate of all 4 premask windows.
    #[inline]
    pub fn iter_all(&self, mut f: impl FnMut(i32, i32)) {
        for q in 0..PRE_WINDOWS {
            self.iter_win(q, &mut f);
            println!("\n")
        }
    }

    // ---- link to the m = 2(N-1) fine windows --------------------------

    /// Fine windows per sector: m/4 = (N-1)/2.
    pub const fn windows_per_sector(&self) -> usize {
        (self.n - 1) / 2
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
        (self.sector_start(s) + i) % total_windows(self.n)
    }

    /// Primary sector of fine window q (border windows go to the sector they start).
    pub const fn sector_of(&self, q: usize) -> usize {
        assert!(q < total_windows(self.n), "window index out of range");
        q / self.windows_per_sector()
    }

    /// Whether fine window q is a candidate of sector s (border windows belong to two sectors).
    pub const fn sector_contains(&self, s: usize, q: usize) -> bool {
        let m = total_windows(self.n);
        (q + m - self.sector_start(s)) % m <= self.windows_per_sector()
    }

    /// Visit the candidate fine windows of sector `s`.
    #[inline]
    pub fn iter_sector(&self, s: usize, mut f: impl FnMut(usize)) {
        for i in 0..self.sector_len() {
            f(self.sector_window(s, i));
        }
    }
}

// ---------------------------------------------------------------------------
// Runtime side: tiny, cache-friendly window list + D4 reconstruction
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub struct MaskList<const N: usize> {
    n: usize,
    points: &'static [Point<i8>],
    offsets: &'static [usize],
    pub cck: &'static [[f64; N]; N],
    /// 4 coarse windows that pick the sector; see `PreMask`.
    pub pre: PreMask,
}

#[derive(Clone, Copy)]
struct Resolved {
    idx: usize,     // which stored mask
    reflect: bool,  // apply (x,y) -> (y,x)
    rotate: bool,   // apply (x,y) -> (-y,x)
}

impl<const N: usize> MaskList<N> {
    pub const fn new(
        n: usize,
        points: &'static [Point<i8>],
        offsets: &'static [usize],
        cck: &'static [[f64; N]; N],
        pre: PreMask,
    ) -> Self {
        Self { n, points, offsets, cck, pre }
    }

    /// m = 2(N-1) directional windows, q = 0..m.
    pub const fn num_windows(&self) -> usize {
        total_windows(self.n)
    }

    /// Bytes of point storage actually kept in memory (masks + premask).
    pub const fn stored_bytes(&self) -> usize {
        self.points.len() * core::mem::size_of::<Point<i8>>() + self.pre.stored_bytes()
    }

    /// Premask (coarse window) whose sector contains fine window q.
    pub const fn premask_of(&self, q: usize) -> usize {
        self.pre.sector_of(q)
    }

    /// Map window q onto (stored mask, reflection?, rotation?).
    const fn resolve(&self, q: usize) -> Resolved {
        let h = self.n - 1; // m/2
        assert!(q < 2 * h, "window index out of range");
        let quarter = h / 2; // m/4 (N odd)
        let rotate = q >= h;
        let r = if rotate { q - h } else { q };
        if r <= quarter {
            Resolved { idx: r, reflect: false, rotate }
        } else {
            Resolved { idx: h - r, reflect: true, rotate }
        }
    }

    /// |S1| for window q (origin + both halves).
    pub const fn len(&self, q: usize) -> usize {
        let r = self.resolve(q);
        1 + 2 * (self.offsets[r.idx + 1] - self.offsets[r.idx])
    }

    /// Visit every relative coordinate (x, y) of S1 for window q.
    #[inline]
    pub fn iter_win(&self, q: usize, mut f: impl FnMut(i32, i32)) {
        let r = self.resolve(q);
        f(0, 0); // hard-coded centre
        for &(px, py) in &self.points[self.offsets[r.idx]..self.offsets[r.idx + 1]] {
            let (mut x, mut y) = (px as i32, py as i32);
            if r.reflect {
                core::mem::swap(&mut x, &mut y); // reflection y = x
            }
            if r.rotate {
                (x, y) = (-y, x); // 90° rotation
            }
            f(x, y);
            f(-x, -y); // 180° rotation (other half-plane)
        }
    }

    /// Visit every relative coordinate (x, y) of S1 for all window
    #[inline]
    pub fn iter_all(&self, mut f: impl FnMut(i32, i32)) {
        for i in 0..self.num_windows() {
            self.iter_win(i, &mut f);
            println!("\n")
        }
    }

    /// Visit every relative coordinate (x, y) of S1 for window q.
    #[inline]
    pub fn iter_win_idx<T, const SIZE: usize>(&self, q: usize, res: &mut [T; SIZE], mut f: impl FnMut(i32, i32, &mut T)) {
        let r = self.resolve(q);
        f(0, 0, &mut res[0]); // hard-coded centre
        for &(px, py) in &self.points[self.offsets[r.idx]..self.offsets[r.idx + 1]] {
            let (mut x, mut y) = (px as i32, py as i32);
            if r.reflect {
                core::mem::swap(&mut x, &mut y); // reflection y = x
            }
            if r.rotate {
                (x, y) = (-y, x); // 90° rotation
            }
            f(x, y, &mut res[q]);
            f(-x, -y, &mut res[q]); // 180° rotation (other half-plane)
        }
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
            let px = i as isize + dx as isize;
            let py = j as isize + dy as isize;
            if px >= 0 && py >= 0 && (px as usize) < width && (py as usize) < height {
                sum += img[py as usize * width + px as usize];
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
        const P: usize = total_half_count::<{ $n }>($w);
        const K: usize = stored_masks($n) + 1;
        const PTS: [Point<i8>; P] = build_points::<{ $n }, P>($w);
        const OFFS: [usize; K] = build_offsets::<{ $n }, K>($w);
        const CCK : [[f64; $n];  $n] = cck_matrix::<{$n}>();
        const PP: usize = total_pre_count::<{ $n }>($t);
        const PRE_PTS: [Point<i8>; PP] = build_pre_points::<{ $n }, PP>($t);
        const PRE: PreMask = PreMask::new($n, &PRE_PTS);
        MaskList::new($n, &PTS, &OFFS, &CCK, PRE)
    }};
}

// ---------------------------------------------------------------------------

/// Stores the all data to make a window 
/// 
/// dim is the $N\timesN$ dimension
/// w is the thickness
/// w is the mask structure itself
pub struct Window<const N: usize> {
    dim: usize,
    w: f64,
    mask: MaskList<N>
}

impl<const N: usize> Window<N> {
    pub const fn new(w: f64, mask: MaskList<N>) -> Self {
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

// Dereferences the Window<N> structure into a MaskList<N>, this enables internal acess to MaskList methods 
impl<const N: usize> Deref for Window<N> {
    type Target = MaskList<N>;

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

/// Predefined $11\times11$ window
///
/// # $11 \times 11$ Windows 
/// ![# $11 \times 11$](https://habdig7oficial.github.io/Lee_Refined_Filter_v2/window11x11.png)
/// # $11 \times 11$ Pre Windows
/// ![# $11 \times 11$](https://habdig7oficial.github.io/Lee_Refined_Filter_v2/window11x11_pre.png)
pub const WINDOW11X11: Window<11> = make_window!(11, 3.0);
/// Predefined $9\times9$ window
///
/// # $9 \times 9$ Windows 
/// ![# $9 \times 9$](https://habdig7oficial.github.io/Lee_Refined_Filter_v2/window9x9.png)
/// # $9 \times 9$ Pre Windows
/// ![# 9 \times 9$](https://habdig7oficial.github.io/Lee_Refined_Filter_v2/window9x9_pre.png)
pub const WINDOW9X9: Window<9> = make_window!(9, 3.0);

#[cfg(test)]
mod tests {
    use super::*;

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

    fn derived<const N: usize>(mask_lst: &MaskList<N>, q: usize) -> Vec<(i32, i32)> {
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
            let th = q as f64 * PI / mm as f64;
            assert!(th >= s as f64 * PI / 4.0 - 1e-12 && th <= (s + 1) as f64 * PI / 4.0 + 1e-12);
        }
        for s in 0..PRE_WINDOWS {
            let mut got = Vec::new();
            m.pre.iter_sector(s, |q| got.push(q));
            assert_eq!(got.len(), m.pre.sector_len());
            assert!(got.iter().all(|&q| m.pre.sector_contains(s, q)));
        }
    }
}