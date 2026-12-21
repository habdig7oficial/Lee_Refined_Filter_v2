//! [`LeeWindows`]: the windows of Lee et al. (2020) exactly as drawn in the paper, as a
//! [`WindowSet`], so the whole pipeline (every backend) runs on them.
//!
//! The point lists are in [`masks`](super::masks), generated from the paper's figures by
//! `scripts/lee2020_masks.py` (see `docs/lee2020/extracted_fig*.png` for the extraction next to
//! the original):
//!
//! | figure | windows | grid | points |
//! |---|---|---|---|
//! | Fig. 1 | 4 preprocessing windows $K\_s$, $\gamma\_s = \frac{3\pi}{32} + s\frac{\pi}{4}$ | $9 \times 9$ | 41, 39, 41, 39 |
//! | Fig. 2 | 20 directional windows $S\_q$, $\theta\_q = \frac{q\pi}{20}$ | $11 \times 11$ | 29 to 37 |
//! | Fig. 3 | omnidirectional $\Omega$ | $5 \times 5$ (drawn in $9 \times 9$) | 25 |
//!
//! The windows are hand-drawn: 3 of the 20 are not point-symmetric ($q = 7, 8, 18$) and the
//! pairs $(q, 20 - q)$ are mostly not mirror images. They are used as drawn.
//!
//! # Angles
//!
//! The paper's angles are counter-clockwise on screen ($y$ up); the offsets are stored with
//! $\Delta y$ = row offset (down), exactly as drawn. [`angle`](WindowSet::angle) and
//! [`pre_angle`](WindowSet::pre_angle) are the paper's values (what eq. 9 averages), and
//! [`screen_angle`](WindowSet::screen_angle) equals [`angle`](WindowSet::angle).
//!
//! # Initial window
//!
//! $\gamma\_s$ falls between two directional windows, so the initial window is the closest one,
//! $q\_0(s) = \operatorname{round}(\gamma\_s \cdot 20 / \pi) = 2, 7, 12, 17$
//! ($\gamma\_s\\, m / \pi = 1.875 + 5s$). A neighbourhood that votes for one sector only gives
//! $\hat\gamma = \gamma\_s$ in either IDW mode and hence $q^\* = q\_0(s)$.
//!
//! # Shared points
//!
//! The union of $K\_s$ and $\Omega$ is grouped into atoms at compile time, as for vieira (see
//! [`coarse`](crate::model::coarse)); the $9 \times 9$ preprocessing windows lie inside the
//! $11 \times 11$ neighbourhood, so the interior is set by the directional windows ($e = 5$).

use core::f64::consts::PI;

use super::masks::{Points, DIRECTIONAL, NUM_PRE, NUM_WINDOWS, OMNI, PRE, SIDE};
use crate::model::vieira::{cck_len, idw_table, Point, ATOM_MASKS, ATOM_STARTS, OMNI_BIT, PRE_WINDOWS};
use crate::model::windows::{Atoms, IdwAngle, WindowSet};

const _: () = assert!(NUM_PRE == PRE_WINDOWS, "the pipeline has 4 preprocessing windows");
const _: () = assert!(NUM_WINDOWS == 2 * (SIDE - 1), "m = 2(N - 1)");

/// Half extent $e$ of the $11 \times 11$ neighbourhood.
const E: i32 = (SIDE / 2) as i32;

/// Whether $(x, y)$ is in the point list `l`.
const fn contains(l: Points, x: i32, y: i32) -> bool {
    let mut k = 0;
    while k < l.len() {
        if l[k].0 as i32 == x && l[k].1 as i32 == y {
            return true;
        }
        k += 1;
    }
    false
}

/// Membership mask of $(x, y)$: bit $s$ if in $K\_s$, [`OMNI_BIT`] if in $\Omega$.
const fn atom_of(x: i32, y: i32) -> usize {
    let mut m = 0;
    let mut s = 0;
    while s < NUM_PRE {
        if contains(PRE[s], x, y) {
            m |= 1 << s;
        }
        s += 1;
    }
    if contains(OMNI, x, y) {
        m |= OMNI_BIT;
    }
    m
}

/// $U$: points of the union of the 4 preprocessing windows and $\Omega$.
const fn union_count() -> usize {
    let mut n = 0;
    let mut y = -E;
    while y <= E {
        let mut x = -E;
        while x <= E {
            if atom_of(x, y) != 0 {
                n += 1;
            }
            x += 1;
        }
        y += 1;
    }
    n
}

/// Points read per centre by the coarse step.
pub const UNION: usize = union_count();

/// The union grouped by atom mask (row-major inside an atom) and the 33 starts.
const fn build_atoms() -> ([Point<i8>; UNION], [u16; ATOM_STARTS]) {
    let mut out = [(0i8, 0i8); UNION];
    let mut start = [0u16; ATOM_STARTS];
    let mut k = 0;
    let mut m = 1;
    while m < ATOM_MASKS {
        let mut y = -E;
        while y <= E {
            let mut x = -E;
            while x <= E {
                if atom_of(x, y) == m {
                    out[k] = (x as i8, y as i8);
                    k += 1;
                }
                x += 1;
            }
            y += 1;
        }
        start[m + 1] = k as u16;
        m += 1;
    }
    assert!(k == UNION, "atoms do not cover the union");
    (out, start)
}

const ATOMS: ([Point<i8>; UNION], [u16; ATOM_STARTS]) = build_atoms();
const IDW: [f64; cck_len(SIDE)] = idw_table::<{ cck_len(SIDE) }>();

/// $q\_0(s) = \operatorname{round}(\gamma\_s\\, m / \pi)$.
const fn initial_window(s: usize) -> usize {
    // $\gamma_s m / \pi = (3 + 8s) m / 32$, rounded half up in integers
    ((3 + 8 * s) * NUM_WINDOWS * 2 + 32) / 64
}

/// The Lee et al. (2020) window set, see the [module docs](self). Use [`LEE2020`].
#[derive(Clone, Copy)]
pub struct LeeWindows {
    atoms: Atoms<'static>,
    idw: &'static [f64],
}

/// The windows of Lee et al. (2020), Figs. 1–3.
pub const LEE2020: LeeWindows = LeeWindows { atoms: Atoms::new(&ATOMS.0, &ATOMS.1), idw: &IDW };

impl LeeWindows {
    /// Offsets of directional window $q$ ($q = m$: $\Omega$).
    pub const fn points(&self, q: usize) -> Points {
        if q == NUM_WINDOWS { OMNI } else { DIRECTIONAL[q] }
    }

    /// Offsets of preprocessing window $s$.
    pub const fn pre_points(&self, s: usize) -> Points {
        PRE[s]
    }
}

impl WindowSet for LeeWindows {
    const SIDE: usize = SIDE;
    const NUM_WINDOWS: usize = NUM_WINDOWS;
    const NAME: &'static str = "lee";

    #[inline(always)]
    fn idw_angle(&self) -> IdwAngle {
        IdwAngle::Literal
    }
    /// $\theta\_q = \frac{q\pi}{20}$.
    #[inline(always)]
    fn angle(&self, q: usize) -> f64 {
        q as f64 * PI / NUM_WINDOWS as f64
    }
    fn screen_angle(&self, q: usize) -> f64 {
        self.angle(q)
    }
    #[inline(always)]
    fn iter_win(&self, q: usize, mut f: impl FnMut(i32, i32)) {
        for &(dx, dy) in self.points(q) {
            f(dx as i32, dy as i32);
        }
    }
    #[inline(always)]
    fn len(&self, q: usize) -> usize {
        self.points(q).len()
    }
    #[inline(always)]
    fn pre_iter(&self, s: usize, mut f: impl FnMut(i32, i32)) {
        for &(dx, dy) in PRE[s] {
            f(dx as i32, dy as i32);
        }
    }
    #[inline(always)]
    fn pre_len(&self, s: usize) -> usize {
        PRE[s].len()
    }
    /// $\gamma\_s = \frac{3\pi}{32} + s\frac{\pi}{4}$.
    #[inline(always)]
    fn pre_angle(&self, s: usize) -> f64 {
        (3 + 8 * s) as f64 * PI / 32.0
    }
    #[inline(always)]
    fn pre_window(&self, s: usize) -> usize {
        initial_window(s)
    }
    #[inline(always)]
    fn atoms(&self) -> Atoms<'_> {
        self.atoms
    }
    #[inline(always)]
    fn idw_table(&self) -> &[f64] {
        self.idw
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{coarse, refine, select, vieira::WINDOW11X11, windows::WithIdw};
    use ndarray::Array2;
    use num_complex::Complex64;
    use std::collections::BTreeSet;

    fn set(f: impl Fn(&mut dyn FnMut(i32, i32))) -> BTreeSet<(i32, i32)> {
        let mut v = BTreeSet::new();
        f(&mut |x, y| assert!(v.insert((x, y)), "duplicate point ({x}, {y})"));
        v
    }

    /// 20 + 4 + 1 windows, inside the grids drawn, every one containing the centre, $\Omega$ the
    /// $5 \times 5$ square, no duplicate points; the counts of the module docs.
    #[test]
    fn windows_are_as_drawn() {
        let w = &LEE2020;
        assert_eq!((w.num_windows(), w.omni()), (20, 20));
        for q in 0..=w.omni() {
            let s = set(|f| w.iter_win(q, f));
            assert_eq!(s.len(), w.len(q));
            assert!(s.contains(&(0, 0)), "window {q} misses the centre");
            assert!(s.iter().all(|&(x, y)| x.abs() <= 5 && y.abs() <= 5), "window {q}");
            assert!((29..=37).contains(&s.len()) || q == w.omni(), "window {q}: {}", s.len());
        }
        let omni = set(|f| w.iter_win(w.omni(), f));
        assert_eq!(omni, (-2..=2).flat_map(|y| (-2..=2).map(move |x| (x, y))).collect());
        let lens: Vec<usize> = (0..4).map(|s| w.pre_len(s)).collect();
        assert_eq!(lens, [41, 39, 41, 39]);
        for s in 0..4 {
            let p = set(|f| w.pre_iter(s, f));
            assert!(p.contains(&(0, 0)) && p.iter().all(|&(x, y)| x.abs() <= 4 && y.abs() <= 4));
        }
    }

    /// The atoms partition the union, and gathering the atoms with bit $s$ (bit 4) rebuilds
    /// $K\_s$ ($\Omega$) exactly.
    #[test]
    fn atoms_partition_the_windows() {
        let (w, a) = (&LEE2020, LEE2020.atoms());
        let all = set(|f| for m in 1..ATOM_MASKS { a.iter_atom(m, &mut *f) });
        assert_eq!(all.len(), UNION);
        for s in 0..4 {
            let got = set(|f| for m in (1..ATOM_MASKS).filter(|m| m >> s & 1 == 1) { a.iter_atom(m, &mut *f) });
            assert_eq!(got, set(|f| w.pre_iter(s, f)), "sector {s}");
        }
        let got = set(|f| for m in (1..ATOM_MASKS).filter(|m| m & OMNI_BIT != 0) { a.iter_atom(m, &mut *f) });
        assert_eq!(got, set(|f| w.iter_win(w.omni(), f)));
    }

    /// $q\_0(s)$ is the window closest to $\gamma\_s$, and a neighbourhood voting for one sector
    /// keeps it in both IDW modes.
    #[test]
    fn initial_windows() {
        let w = &LEE2020;
        let q0: Vec<usize> = (0..4).map(|s| w.pre_window(s)).collect();
        assert_eq!(q0, [2, 7, 12, 17]);
        for s in 0..4 {
            assert_eq!((w.pre_angle(s) * 20.0 / PI).round() as usize, q0[s]);
            let cm = Array2::from_elem((13, 13), coarse::Narrowed { sector: s, window: q0[s], magnitude: 0.8, omni_h2: 0.0 });
            for mode in [IdwAngle::Literal, IdwAngle::Doubled] {
                assert!(refine::refine_all(&WithIdw::new(w, mode), &cm).iter().all(|&q| q == q0[s]), "s = {s}, {mode:?}");
            }
        }
    }

    /// The pipeline is generic: per-centre kernels equal the whole-image (sequential = parallel)
    /// versions, coarse decisions equal a direct per-window mean, and the Lee windows reach a
    /// different but legitimate result from vieira's on the same image.
    #[test]
    fn pipeline_runs_on_lee_windows() {
        let w = &LEE2020;
        let (rows, cols) = (31, 37);
        let z = Array2::from_shape_fn((rows, cols), |(y, x)| {
            let (x, y) = (x as f64, y as f64);
            Complex64::from_polar(1.0, 0.6 * x - 0.3 * y + 0.02 * x * y + 0.8 * (5.1 * x * y).sin())
        });
        let c = coarse::narrow_down_all(w, &z);
        assert_eq!(coarse::narrow_down_par(w, &z, (4, 9)), c);
        let r = refine::refine_all(w, &c);
        assert_eq!(refine::refine_par(w, &c), r);
        let s = select::select_all(w, &z, &c, &r);
        assert_eq!(select::select_par(w, &z, &c, &r), s);
        for ((rr, cc), n) in c.indexed_iter() {
            let (i, j) = (cc + 5, rr + 5);
            // direct means over each preprocessing window
            let h: Vec<f64> = (0..4)
                .map(|k| {
                    let mut acc = Complex64::new(0.0, 0.0);
                    w.pre_iter(k, |dx, dy| acc += z[((j as i32 + dy) as usize, (i as i32 + dx) as usize)]);
                    (acc / w.pre_len(k) as f64).norm()
                })
                .collect();
            let best = h.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            assert!((n.magnitude - best).abs() < 1e-12);
            assert!(h[n.sector] >= best - 1e-12);
            assert_eq!(n.window, w.pre_window(n.sector));
        }
        // the public pipeline: single = rayon bit for bit; vieira on the same image, same shape
        let raw = z.as_slice().unwrap();
        let a = crate::sar_filter(w, raw, rows, cols);
        assert_eq!(a.dim(), s.dim());
        assert_eq!(crate::sar_filter_par(w, raw, rows, cols, (5, 7)), a);
        assert_eq!(crate::sar_filter(&WINDOW11X11, raw, rows, cols).dim(), s.dim());
    }

    /// The literal IDW sends a neighbourhood split between sector 0 ($\gamma = 3\pi/32$) and
    /// sector 3 ($27\pi/32$, the same axis up to $\frac{\pi}{4}$ through $0$) to
    /// $\approx \frac{\pi}{2}$, the perpendicular; the doubled angle keeps it near the
    /// horizontal.
    #[test]
    fn literal_fails_at_the_wrap_doubled_does_not() {
        let cm = Array2::from_shape_fn((11, 11), |(_, c)| {
            let s = if c < 5 { 0 } else { 3 };
            coarse::Narrowed { sector: s, window: LEE2020.pre_window(s), magnitude: 0.9, omni_h2: 0.0 }
        });
        let lit = refine::refine_all(&LEE2020, &cm)[(5, 5)];
        let dbl = refine::refine_all(&WithIdw::new(&LEE2020, IdwAngle::Doubled), &cm)[(5, 5)];
        assert!((9..=11).contains(&lit), "literal q* = {lit}");
        assert!(dbl <= 1 || dbl >= 19, "doubled q* = {dbl}");
    }
}
