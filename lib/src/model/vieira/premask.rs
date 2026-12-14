//! Coarse directional windows ("premask") used to pick the sector of the fringe
//! direction before the fine refinement, and the per-pixel [`PreMask::narrow_down`].
//!
//! # Geometry
//!
//! Sector $0$ is the bow-tie $W \cup -W$, where the wedge $W$ is the right triangle
//! $(0, 0),\ (L, 0),\ (L, L)$, $L = \frac{N}{2}$ (it reaches the window border), grown outward by a
//! stroke of thickness $t$ ([`PRE_THICKNESS`] by default) with mitred corners. The other
//! sectors are its images under $\sigma$, $\rho$, $\rho\sigma$ (see [`symmetry`](super::symmetry)).
//!
//! # Closed form (change from the previous version)
//!
//! The previous implementation (a port of `scripts/min.py`) tested each lattice point
//! against the triangle and against the 3 stroke quads (6 more triangles), after computing
//! edge normals, mitre corners and a square root, i.e. up to 7 point-in-triangle tests per
//! point. But a convex polygon united with its mitred outward edge strips is exactly the
//! polygon with every edge moved outward by $t$, so $W$ is the intersection of 3 half-planes
//! $n_i \cdot p \le n_i \cdot v_i + t$ (outward unit normals $n_i$):
//!
//! $$W = \{ (x, y) : -y \le t \} \cap \{ (x, y) : x \le L + t \} \cap
//!       \Big\{ (x, y) : \tfrac{y - x}{\sqrt{2}} \le t \Big\}.$$
//!
//! Inside the window $x \le e = \lfloor N/2 \rfloor < L$, so the middle constraint always holds
//! and membership reduces to two comparisons:
//!
//! $$(x, y) \in W \iff y \ge -t \ \land\ y - x \le \sqrt{2}\,t.$$
//!
//! Same point sets for every $N$ and $t \ge 0$ (checked against the old triangle + stroke
//! construction in the tests), and the closed form makes the shape explicit: a band of
//! slopes between $0$ and $1$ thickened by $t$, i.e. directions $\theta \in [0, \frac{\pi}{4}]$.
//!
//! # Storage
//!
//! As for the fine windows only the origin and the half-plane
//! $H = \{x > 0 \lor (x = 0 \land y > 0)\}$ of $W \cup -W$ are stored, once for all
//! 4 sectors: [`total_pre_count`] gives the exact size $PP$, [`build_pre_points`] fills it.

use num_complex::Complex64;
use ndarray::{ArrayBase, Data, Ix2};

use super::{Point, geometry::*, symmetry::{dispatch, Kind}};

/// Default stroke thickness $t$ of the premask (value used in `min.py`).
pub const PRE_THICKNESS: f64 = 1.0;

/// Number of coarse directional windows (sectors).
pub const PRE_WINDOWS: usize = 4;

/// $\sqrt{2}$ (`f64::sqrt` is not `const`).
const SQRT_2: f64 = core::f64::consts::SQRT_2;
/// Tolerance so lattice points on the boundary are kept consistently.
const EPS: f64 = 1e-9;

/// $(x, y) \in W \iff y \ge -t \land y - x \le \sqrt{2}\,t$ (the base wedge, see the module docs).
const fn in_wedge(x: i32, y: i32, t: f64) -> bool {
    let (x, y) = (x as f64, y as f64);
    y >= -t - EPS && y - x <= SQRT_2 * t + EPS
}

/// $(x, y) \in W \cup -W$: the point-symmetric bow-tie of sector 0.
const fn in_pre(x: i32, y: i32, t: f64) -> bool {
    in_wedge(x, y, t) || in_wedge(-x, -y, t)
}

/// Pass 1: number of stored premask points $PP = 1 + \vert H \cap (W \cup -W) \vert$
/// (origin + half-plane, clipped to $N \times N$).
pub const fn total_pre_count<const N: usize>(t: f64) -> usize {
    assert!(t >= 0.0, "premask thickness must be >= 0");
    let _ = stored_masks(N); // validates N
    let e = half_extent::<N>();
    let mut count = 1; // origin
    let mut y = -e;
    while y <= e {
        let mut x = -e;
        while x <= e {
            if is_half(x, y) && in_pre(x, y, t) {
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
    let mut out = [(0i8, 0i8); PP];
    let mut k = 1; // out[0] is the origin
    let mut y = -e;
    while y <= e {
        let mut x = -e;
        while x <= e {
            if is_half(x, y) && in_pre(x, y, t) {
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

/// 4 coarse directional windows, compressed with the same $D_4$ logic as
/// [`MaskList`](super::MaskList).
///
/// Window $s$ covers fringe directions $\theta \in [\frac{s\pi}{4}, \frac{(s+1)\pi}{4}]$ (mod $\pi$):
///   * $s = 0$: base, $g = \mathrm{id}$ (octant $0..\frac{\pi}{4}$)
///   * $s = 1$: $g = \sigma$, reflection $y = x$ ($\frac{\pi}{4}..\frac{\pi}{2}$)
///   * $s = 2$: $g = \rho$, $90°$ rotation ($\frac{\pi}{2}..\frac{3\pi}{4}$)
///   * $s = 3$: $g = \rho\sigma$ ($\frac{3\pi}{4}..\pi$)
///
/// Each window is $g(W \cup -W)$, see the [module docs](self).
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
    // Whole-image versions (`narrow_down_all`, `narrow_down_par`) live in `super::image`.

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

}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mask_list;
    use core::f64::consts::PI;
    use ndarray::Array2;

    // ---- reference: the previous triangle + mitred stroke construction (min.py) ----

    fn orient(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
        (p.0 - b.0) * (a.1 - b.1) - (a.0 - b.0) * (p.1 - b.1)
    }

    /// Point-in-triangle, either winding, boundary included.
    fn in_tri(p: (f64, f64), v0: (f64, f64), v1: (f64, f64), v2: (f64, f64)) -> bool {
        let d = [orient(p, v0, v1), orient(p, v1, v2), orient(p, v2, v0)];
        let (lo, hi) = (d.iter().cloned().fold(f64::MAX, f64::min), d.iter().cloned().fold(f64::MIN, f64::max));
        !(lo < -1e-9 && hi > 1e-9)
    }

    /// Outward stroke of thickness $t$: one mitred quad per edge.
    fn stroke_quads(v: [(f64, f64); 3], t: f64) -> [[(f64, f64); 4]; 3] {
        let c = ((v[0].0 + v[1].0 + v[2].0) / 3.0, (v[0].1 + v[1].1 + v[2].1) / 3.0);
        let mut dirs = [(0.0, 0.0); 3];
        let mut nrm = [(0.0, 0.0); 3];
        for i in 0..3 {
            let (a, b) = (v[i], v[(i + 1) % 3]);
            let len = ((b.0 - a.0).powi(2) + (b.1 - a.1).powi(2)).sqrt();
            let d = ((b.0 - a.0) / len, (b.1 - a.1) / len);
            let m = (0.5 * (a.0 + b.0), 0.5 * (a.1 + b.1));
            let mut n = (d.1, -d.0);
            if n.0 * (m.0 - c.0) + n.1 * (m.1 - c.1) < 0.0 { n = (-n.0, -n.1); }
            dirs[i] = d;
            nrm[i] = n;
        }
        let mut corners = [(0.0, 0.0); 3];
        for i in 0..3 {
            let p = (i + 2) % 3;
            let pa = (v[i].0 + t * nrm[p].0, v[i].1 + t * nrm[p].1);
            let pb = (v[i].0 + t * nrm[i].0, v[i].1 + t * nrm[i].1);
            let den = dirs[p].0 * dirs[i].1 - dirs[p].1 * dirs[i].0;
            let s = ((pb.0 - pa.0) * dirs[i].1 - (pb.1 - pa.1) * dirs[i].0) / den;
            corners[i] = (pa.0 + s * dirs[p].0, pa.1 + s * dirs[p].1);
        }
        core::array::from_fn(|i| [v[i], v[(i + 1) % 3], corners[(i + 1) % 3], corners[i]])
    }

    /// Brute force: build the triangle of sector $s$ explicitly (no $D_4$ tricks),
    /// stroke it, and symmetrise by $180°$.
    fn direct_pre<const N: usize>(s: usize, t: f64) -> Vec<(i32, i32)> {
        let l = N as f64 / 2.0;
        let verts = match s {
            0 => [(0.0, 0.0), (l, 0.0), (l, l)],
            1 => [(0.0, 0.0), (0.0, l), (l, l)],
            2 => [(0.0, 0.0), (0.0, l), (-l, l)],
            _ => [(0.0, 0.0), (-l, 0.0), (-l, l)],
        };
        let quads = stroke_quads(verts, t);
        let hit = |x: i32, y: i32| {
            let p = (x as f64, y as f64);
            in_tri(p, verts[0], verts[1], verts[2])
                || (t > 0.0 && quads.iter().any(|q| in_tri(p, q[0], q[1], q[2]) || in_tri(p, q[0], q[2], q[3])))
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
        ($n:expr, $t:expr) => {{
            let m = mask_list!($n, 3.0, $t);
            for s in 0..PRE_WINDOWS {
                let mut d = Vec::new();
                m.pre.iter_win(s, |x, y| d.push((x, y)));
                d.sort();
                assert_eq!(d, direct_pre::<{ $n }>(s, $t), "N={} t={} s={}", $n, $t, s);
                assert_eq!(m.pre.len(s), d.len());
            }
        }};
    }

    /// The closed-form wedge equals the old triangle + mitred stroke for every tested $N$, $t$.
    #[test]
    fn premask_matches_triangle_and_stroke() {
        check_pre!(5, 0.0);
        check_pre!(5, 1.0);
        check_pre!(9, 1.0);
        check_pre!(9, 0.5);
        check_pre!(11, 0.0);
        check_pre!(11, 0.5);
        check_pre!(11, 1.0);
        check_pre!(11, 1.5);
        check_pre!(11, 2.0);
        check_pre!(13, 1.0);
        check_pre!(21, 2.0);
        check_pre!(21, 3.0);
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
