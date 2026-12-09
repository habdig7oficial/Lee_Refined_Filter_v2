//! Implements the algorithm imporvement of [ (Vieira et al., 2026) ](https://doi.org/10.5281/zenodo.22985225)
//! Directional strip masks for the refined Lee filter, built at compile time
//! and stored using $D_4$ symmetry
//!
//! $S_1 = {(x, y) \in \mathbb{Z}^2 \; \middle\vert{} \; \vert x \: \sin \, \theta - y \: \cos \, \theta \vert \leq \frac{w}{2}}$
//!
//! Symmetries used (N odd, so the window is centred on the origin):
//!   * 180° rotation (x,y)->(-x,-y): every strip is point-symmetric, so only
//!     one half-plane of points is stored; the other half is -p. Origin is
//!     hard-coded.
//!   * reflection y=x, (x,y)->(y,x): maps θ -> π/2-θ, so only θ in [0, π/4]
//!     is stored (q = 0..=(N-1)/2).
//!   * 90° rotation (x,y)->(-y,x): maps θ -> θ+π/2, i.e. q -> q + (N-1).
//!
//! Needs Rust 1.82+ (floating point in `const fn`).

use core::f64::consts::{PI, TAU};
use num_traits::Float;
use ndarray::{ArrayBase, Ix2, Data};
use std::ops::{Deref};

// ---------------------------------------------------------------------------
// const sin / cos (f64::sin / f64::cos are not const)
// ---------------------------------------------------------------------------

/// Wrap angle into [-π, π).
const fn wrap(theta: f64) -> f64 {
    let t = theta / TAU + 0.5;
    let mut k = t as i64;
    if (k as f64) > t {
        k -= 1; // floor for negatives
    }
    theta - (k as f64) * TAU
}

const fn sin(theta: f64) -> f64 {
    let x = wrap(theta);
    let x2 = x * x;
    let (mut term, mut sum, mut n) = (x, x, 1.0);
    let mut i = 0;
    while i < 20 {
        term *= -x2 / ((n + 1.0) * (n + 2.0));
        sum += term;
        n += 2.0;
        i += 1;
    }
    sum
}

const fn cos(theta: f64) -> f64 {
    sin(theta + PI / 2.0)
}

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

/// total_windows $= m = 2 \cdot (N - 1)$
pub const fn total_windows(n: usize) -> usize {
    assert!(n >= 2, "N must be at least 2");
    2 * (n - 1)
}

/// Number of masks that must actually be stored: q = 0..=(N-1)/2 (θ ∈ [0, π/4]).
pub const fn stored_masks(n: usize) -> usize {
    assert!(
        n >= 3 && n % 2 == 1 && n <= 255,
        "N must be odd and in 3..=255"
    );
    (n - 1) / 2 + 1
}

/// Window coordinates run over -(N/2)..=(N/2).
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

/// One half-plane of Z² \ {0}; the other half is the 180° rotation of it.
const fn is_half(x: i32, y: i32) -> bool {
    x > 0 || (x == 0 && y > 0)
}

// ---------------------------------------------------------------------------
// Compile-time passes
// ---------------------------------------------------------------------------

/// Half-plane point count (origin excluded) of stored mask `idx`.
const fn half_count<const N: usize>(idx: usize, w: f64) -> usize {
    let t = stored_angle(N, idx);
    let (s, c) = (sin(t), cos(t));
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

/// Pass 3: fill the flat, exactly-sized point array (P = total_half_count).
pub const fn build_points<const N: usize, const P: usize>(w: f64) -> [(i8, i8); P] {
    let e = half_extent::<N>();
    let mut out = [(0i8, 0i8); P];
    let mut k = 0;
    let mut idx = 0;
    while idx < stored_masks(N) {
        let t = stored_angle(N, idx);
        let (s, c) = (sin(t), cos(t));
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
            matrix[i][j] = 1.0 / crate::sqrt(x * x + y * y);
            j += 1;
        }
        i += 1;
    }

    return matrix;
}

// ---------------------------------------------------------------------------
// Runtime side: tiny, cache-friendly window list + D4 reconstruction
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub struct MaskList<const N: usize> {
    n: usize,
    points: &'static [(i8, i8)],
    offsets: &'static [usize],
    pub cck: &'static [[f64; N]; N]
}

#[derive(Clone, Copy)]
struct Resolved {
    idx: usize,     // which stored mask
    reflect: bool,  // apply (x,y) -> (y,x)
    rotate: bool,   // apply (x,y) -> (-y,x)
}

impl<const N: usize> MaskList<N> {
    pub const fn new(n: usize, points: &'static [(i8, i8)], offsets: &'static [usize], cck: &'static [[f64; N]; N]) -> Self {
        Self { n, points, offsets, cck }
    }

    /// m = 2(N-1) directional windows, q = 0..m.
    pub const fn num_windows(&self) -> usize {
        total_windows(self.n)
    }

    /// Bytes of point storage actually kept in memory.
    pub const fn stored_bytes(&self) -> usize {
        self.points.len() * core::mem::size_of::<(i8, i8)>()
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

/// Build a `MaskList` entirely at compile time (N odd, w = strip width).
/// N and w must be const expressions.
/// Size of the $N \times N$ Sliding window. In Lee 2020 the default size is $11 \times 11$
#[macro_export]
macro_rules! mask_list {
    ($n:expr, $w:expr) => {{
        const P: usize = total_half_count::<{ $n }>($w);
        const K: usize = stored_masks($n) + 1;
        const PTS: [(i8, i8); P] = build_points::<{ $n }, P>($w);
        const OFFS: [usize; K] = build_offsets::<{ $n }, K>($w);
        const CCK : [[f64; $n];  $n] = cck_matrix::<{$n}>();
        MaskList::new($n, &PTS, &OFFS, &CCK)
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
    }
}

/// Predefined $11\times11$ window
pub const WINDOW11X11: Window<11> = make_window!(11, 3.0);
/// Predefined $9\times9$ window
pub const WINDOW9X9: Window<9> = make_window!(9, 3.0);


#[cfg(test)]
mod tests {
    use super::*;

    fn direct<const N: usize>(q: usize, w: f64) -> Vec<(i32, i32)> {
        let t = (q as f64) * PI / (total_windows(N) as f64);
        let (s, c) = (sin(t), cos(t));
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

    #[test]
    fn iter_all_provides_each_masked_window_and_its_samples() {
        let masks = mask_list!(3, 1.0);
        let arr = ndarray::array![[1.0, 2.0], [3.0, 4.0]];
        let mut calls = 0;
        let mut top_left_horizontal = None;

        masks.iter_all(&arr, |q, i, j, samples| {
            calls += 1;
            if q == 0 && i == 0 && j == 0 {
                top_left_horizontal = Some(samples.to_vec());
            }
        });

        assert_eq!(calls, masks.num_windows() * arr.len());
        assert_eq!(
            top_left_horizontal,
            Some(vec![(0, 0, 1.0), (1, 0, 2.0)])
        );
    }
}