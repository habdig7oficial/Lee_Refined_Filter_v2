//! Adaptive strip width of the MMSE stage (vieira windows).
//!
//! Vieira's strip $q$ is $\vert x\sin\theta\_q - y\cos\theta\_q\vert \le \frac{w}{2}$. A fixed width is
//! a compromise (`scripts/strip_width_study.py`): low coherence on gentle fringes wants wide strips
//! (more pixels to average), steep fringes and high coherence want narrow ones (a wide strip mixes
//! neighbouring fringe levels). [`Adaptive`] picks $w$ per centre:
//!
//! * the **window selection** (coarse step, IDW, strip vs. $\Omega$) is unchanged: it runs on the
//!   $w = 3$ strips of `base`, so $\hat q$ and $h\_{\hat q}$ are those of the fixed default;
//! * the **MMSE stage** averages strip $\hat q$ of width $w\_i$, $i$ given by a [`StripRule`] table
//!   over the noise limit $\psi\_\xi(\vert\rho\vert, L)$ and the local fringe rate $\hat k$
//!   ([`fringe`](crate::model::fringe)); $\Omega$ is used as is.
//!
//! The table ([`strip_table`]) is calibrated offline on simulated interferograms with known phase
//! (`scripts/adaptive_width.py calibrate`): in each $(\psi\_\xi, \hat k)$ cell it holds the width with
//! the lowest squared error of the filtered phase. Validation and numbers: `adaptive_width.md`.
//!
//! [`Adaptive::fixed`] gives the same type with one width everywhere (manual choice);
//! `FIXED9[i]` / `FIXED11[i]` use [`STRIP_WIDTHS`]`[i]`, and `FIXED9[DEFAULT_INDEX]` equals the
//! plain $w = 3$ window set.

use super::{MaskList, PRE_POINTS_11X11, PRE_POINTS_9X9};
use crate::model::windows::{Atoms, IdwAngle, StripRule, WindowSet};

#[path = "strip_table.rs"]
pub mod strip_table;

/// Candidate strip widths $w$, compiled for $N = 9$ and $11$.
pub const STRIP_WIDTHS: [f64; 11] = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0];
/// Index of the default $w = 3$ in [`STRIP_WIDTHS`].
pub const DEFAULT_INDEX: usize = 4;

macro_rules! strips {
    ($n:literal) => {
        [
            crate::mask_list!($n, 1.0), crate::mask_list!($n, 1.5), crate::mask_list!($n, 2.0), crate::mask_list!($n, 2.5),
            crate::mask_list!($n, 3.0), crate::mask_list!($n, 3.5), crate::mask_list!($n, 4.0), crate::mask_list!($n, 4.5),
            crate::mask_list!($n, 5.0), crate::mask_list!($n, 6.0), crate::mask_list!($n, 7.0),
        ]
    };
}

/// $9 \times 9$ strips of every [`STRIP_WIDTHS`] width (same premask and $\Omega$).
pub static STRIPS9: [MaskList<9, PRE_POINTS_9X9>; 11] = strips!(9);
/// $11 \times 11$ strips of every [`STRIP_WIDTHS`] width.
pub static STRIPS11: [MaskList<11, PRE_POINTS_11X11>; 11] = strips!(11);

/// One-entry tables `[i]`: fixed width $i$.
static FIXED_TABLES: [[u8; 1]; 11] = [[0], [1], [2], [3], [4], [5], [6], [7], [8], [9], [10]];

/// A vieira window set whose MMSE strip width is chosen per centre. See the [module docs](self).
pub struct Adaptive<W: 'static> {
    /// Windows of the selection stages ($w = 3$).
    pub base: &'static W,
    /// The candidate strips, `strips[i]` of width `rule.widths[i]`.
    pub strips: &'static [W],
    /// The width rule.
    pub rule: StripRule<'static>,
}

impl<W: 'static> Clone for Adaptive<W> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<W: 'static> Copy for Adaptive<W> {}

impl<W: 'static> Adaptive<W> {
    /// Checks the rule against the candidates.
    pub const fn new(base: &'static W, strips: &'static [W], rule: StripRule<'static>) -> Self {
        assert!(strips.len() == rule.widths.len(), "one strip set per width");
        rule.check();
        Self { base, strips, rule }
    }

    /// Width [`STRIP_WIDTHS`]`[i]` everywhere (no fringe rate needed).
    pub const fn fixed(base: &'static W, strips: &'static [W], i: usize) -> Self {
        Self::new(base, strips, StripRule { widths: &STRIP_WIDTHS, psi_edges: &[], k_edges: &[], table: &FIXED_TABLES[i] })
    }
}

const fn rule(table: &'static [u8]) -> StripRule<'static> {
    StripRule { widths: &STRIP_WIDTHS, psi_edges: &strip_table::PSI_EDGES, k_edges: &strip_table::K_EDGES, table }
}

/// Adaptive $9 \times 9$: the default window set of the full filter.
pub static ADAPTIVE9: Adaptive<MaskList<9, PRE_POINTS_9X9>> = Adaptive::new(&STRIPS9[DEFAULT_INDEX], &STRIPS9, rule(&strip_table::TABLE9));
/// Adaptive $11 \times 11$.
pub static ADAPTIVE11: Adaptive<MaskList<11, PRE_POINTS_11X11>> = Adaptive::new(&STRIPS11[DEFAULT_INDEX], &STRIPS11, rule(&strip_table::TABLE11));

const fn fixed_all<W: 'static, const N: usize>(strips: &'static [W; N]) -> [Adaptive<W>; N] {
    let mut out = [Adaptive::fixed(&strips[DEFAULT_INDEX], strips, DEFAULT_INDEX); N];
    let mut i = 0;
    while i < N {
        out[i] = Adaptive::fixed(&strips[DEFAULT_INDEX], strips, i);
        i += 1;
    }
    out
}

/// $9 \times 9$ with the MMSE strip width fixed to [`STRIP_WIDTHS`]`[i]` (selection at $w = 3$).
pub static FIXED9: [Adaptive<MaskList<9, PRE_POINTS_9X9>>; 11] = fixed_all(&STRIPS9);
/// $11 \times 11$ with a fixed MMSE strip width.
pub static FIXED11: [Adaptive<MaskList<11, PRE_POINTS_11X11>>; 11] = fixed_all(&STRIPS11);

impl<W: WindowSet + 'static> WindowSet for Adaptive<W> {
    const SIDE: usize = W::SIDE;
    const NUM_WINDOWS: usize = W::NUM_WINDOWS;
    const NAME: &'static str = W::NAME;

    #[inline(always)]
    fn idw_angle(&self) -> IdwAngle {
        self.base.idw_angle()
    }
    #[inline(always)]
    fn angle(&self, q: usize) -> f64 {
        self.base.angle(q)
    }
    fn screen_angle(&self, q: usize) -> f64 {
        self.base.screen_angle(q)
    }
    #[inline(always)]
    fn iter_win(&self, q: usize, f: impl FnMut(i32, i32)) {
        self.base.iter_win(q, f)
    }
    #[inline(always)]
    fn len(&self, q: usize) -> usize {
        self.base.len(q)
    }
    #[inline(always)]
    fn pre_iter(&self, s: usize, f: impl FnMut(i32, i32)) {
        self.base.pre_iter(s, f)
    }
    #[inline(always)]
    fn pre_len(&self, s: usize) -> usize {
        self.base.pre_len(s)
    }
    #[inline(always)]
    fn pre_angle(&self, s: usize) -> f64 {
        self.base.pre_angle(s)
    }
    #[inline(always)]
    fn pre_window(&self, s: usize) -> usize {
        self.base.pre_window(s)
    }
    #[inline(always)]
    fn atoms(&self) -> Atoms<'_> {
        self.base.atoms()
    }
    #[inline(always)]
    fn idw_table(&self) -> &[f64] {
        self.base.idw_table()
    }
    #[inline(always)]
    fn strip_rule(&self) -> Option<&StripRule<'_>> {
        Some(&self.rule)
    }
    #[inline(always)]
    fn iter_strip(&self, wi: usize, q: usize, f: impl FnMut(i32, i32)) {
        self.strips[wi].iter_win(q, f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::fringe::fringe_map;
    use crate::model::vieira::{WINDOW11X11, WINDOW9X9};
    use crate::noise::NoiseConfig;
    use crate::{lee2020_filter, lee2020_filter_par, sar_filter, FilterOptions};
    use num_complex::Complex;
    use std::sync::atomic::AtomicBool;

    /// The strips of one window are nested in the width (the GPU MMSE pass relies on it to add a
    /// strip's points level by level, `gpu::mmse_points`).
    #[test]
    fn strips_are_nested_in_the_width() {
        fn check<W: WindowSet>(strips: &[W]) {
            let m = strips[0].num_windows();
            for q in 0..m {
                let pts = |i: usize| {
                    let mut v = Vec::new();
                    strips[i].iter_win(q, |dx, dy| v.push((dx, dy)));
                    v
                };
                for i in 1..strips.len() {
                    let (a, b) = (pts(i - 1), pts(i));
                    assert!(a.iter().all(|p| b.contains(p)), "strip {q}: width {} not inside width {}", STRIP_WIDTHS[i - 1], STRIP_WIDTHS[i]);
                }
            }
        }
        check(&STRIPS9);
        check(&STRIPS11);
    }

    fn noisy(rows: usize, cols: usize, seed: u64, slope: f64, sigma: f64) -> Vec<Complex<f32>> {
        let mut s = seed;
        (0..rows * cols)
            .map(|k| {
                let (x, y) = ((k % cols) as f64, (k / cols) as f64);
                let p = slope * (x + 0.4 * y) + 0.002 * x * x + sigma * crate::testutil::lcg(&mut s);
                Complex::new(p.cos() as f32, p.sin() as f32)
            })
            .collect()
    }

    /// The candidate strips: $w = 3$ is the predefined window, and wider strips contain narrower
    /// ones (the strip condition is monotone in $w$), for every direction.
    #[test]
    fn strips_nest_and_include_the_default() {
        for q in 0..WINDOW9X9.num_windows() {
            let list = |m: &MaskList<9, PRE_POINTS_9X9>| {
                let mut v = Vec::new();
                WindowSet::iter_win(m, q, |dx, dy| v.push((dx, dy)));
                v.sort();
                v
            };
            assert_eq!(list(&STRIPS9[DEFAULT_INDEX]), list(&WINDOW9X9));
            for i in 1..STRIP_WIDTHS.len() {
                let (a, b) = (list(&STRIPS9[i - 1]), list(&STRIPS9[i]));
                assert!(a.iter().all(|p| b.contains(p)) && a.len() <= b.len(), "q {q}, w {}", STRIP_WIDTHS[i]);
            }
        }
        assert_eq!(STRIPS11[DEFAULT_INDEX].len(3), WINDOW11X11.len(3));
    }

    /// `pick`: a value equal to an edge falls in the upper bin; the table is row-major in the
    /// $\psi\_\xi$ bin.
    #[test]
    fn pick_bins() {
        let r = StripRule { widths: &STRIP_WIDTHS, psi_edges: &[1.0, 2.0], k_edges: &[0.5], table: &[0, 1, 2, 3, 4, 5] };
        r.check();
        assert_eq!(r.pick(0.5, 0.1), 0);
        assert_eq!(r.pick(0.5, 0.5), 1);
        assert_eq!(r.pick(1.0, 0.0), 2);
        assert_eq!(r.pick(1.5, 9.0), 3);
        assert_eq!(r.pick(2.0, 0.49), 4);
        assert_eq!(r.pick(7.0, 0.7), 5);
        assert!(r.uses_fringe_rate());
        assert!(!FIXED9[2].rule.uses_fringe_rate());
        assert_eq!(FIXED9[2].rule.pick(0.1, 3.0), 2);
    }

    #[test]
    #[should_panic(expected = "wrong size")]
    fn bad_table_is_rejected() {
        StripRule { widths: &STRIP_WIDTHS, psi_edges: &[1.0], k_edges: &[], table: &[0] }.check();
    }

    /// The window selection is the base's (the $w = 3$ strips), whatever the MMSE widths.
    #[test]
    fn selection_is_unchanged() {
        let z = noisy(40, 50, 1, 0.3, 0.8);
        let base = sar_filter(&*WINDOW9X9, &z, 40, 50);
        assert_eq!(sar_filter(&ADAPTIVE9, &z, 40, 50), base);
        assert_eq!(sar_filter(&FIXED9[0], &z, 40, 50), base);
    }

    /// Fixed $w = 3$ is the plain window set (bit for bit, apart from the reported width), and
    /// a fixed width reports that width on strips and $0$ on $\Omega$.
    #[test]
    fn fixed_default_equals_the_plain_window() {
        let z = noisy(45, 52, 2, 0.4, 1.0);
        let noise = NoiseConfig::new(4.0).build();
        let o = FilterOptions::default();
        let plain = lee2020_filter(&*WINDOW9X9, &z, None, 45, 52, &noise, &o);
        let fixed = lee2020_filter(&FIXED9[DEFAULT_INDEX], &z, None, 45, 52, &noise, &o);
        let sel = sar_filter(&*WINDOW9X9, &z, 45, 52);
        for ((a, b), s) in plain.iter().zip(fixed.iter()).zip(sel.iter()) {
            assert_eq!((a.phase, a.b, a.rho, a.count), (b.phase, b.b, b.rho, b.count));
            assert_eq!(a.width, 0.0);
            assert_eq!(b.width, if s.window == WINDOW9X9.omni() { 0.0 } else { 3.0 });
        }
    }

    /// The adaptive filter is, pixel by pixel, the fixed-width filter of the width the rule picks
    /// from $(\psi\_\xi(\vert\rho\vert), \hat k)$: exactly, for every pixel (strips) or the common
    /// $\Omega$ result. Checked for 9×9 and 11×11, with the coherence raster and the local estimate.
    #[test]
    fn adaptive_is_the_picked_fixed_width_per_pixel() {
        let (rows, cols) = (48, 57);
        let noise = NoiseConfig::new(2.0).build();
        let o = FilterOptions::default();
        let mut s = 9;
        let coh: Vec<f64> = (0..rows * cols).map(|_| 0.55 + 0.44 * crate::testutil::lcg(&mut s)).collect();
        for (seed, slope, sigma) in [(3, 0.15, 1.2), (4, 0.9, 0.4), (5, 0.4, 2.0)] {
            let z = noisy(rows, cols, seed, slope, sigma);
            let u = ndarray::Array2::from_shape_vec((rows, cols), z.iter().map(crate::phasor).collect()).unwrap();
            for c in [None, Some(&coh[..])] {
                macro_rules! check {
                    ($ad:expr, $fixed:expr, $e:expr) => {{
                        let ad = lee2020_filter($ad, &z, c, rows, cols, &noise, &o);
                        let k = fringe_map(&u.view(), $e, false, &AtomicBool::new(false)).unwrap();
                        let runs: Vec<_> = $fixed.iter().map(|f| lee2020_filter(f, &z, c, rows, cols, &noise, &o)).collect();
                        let mut seen = std::collections::BTreeSet::new();
                        for ((a, b), x) in ad.indexed_iter() {
                            let wi = if x.width == 0.0 {
                                DEFAULT_INDEX // Omega: every width gives the same result
                            } else {
                                let wi = $ad.rule.pick(noise.stats(x.rho).0, k[(a, b)]);
                                assert_eq!(x.width, STRIP_WIDTHS[wi]);
                                seen.insert(wi);
                                wi
                            };
                            let f = runs[wi][(a, b)];
                            assert_eq!((x.phase, x.b, x.rho, x.count), (f.phase, f.b, f.rho, f.count), "({a}, {b})");
                        }
                        seen
                    }};
                }
                let s9 = check!(&ADAPTIVE9, FIXED9, 4);
                let s11 = check!(&ADAPTIVE11, FIXED11, 5);
                assert!(s9.len() >= 2 && s11.len() >= 2, "{s9:?} {s11:?}"); // the rule really varies the width
            }
        }
    }

    /// Parallel = sequential, bit for bit (the fringe map included).
    #[test]
    fn adaptive_parallel_is_bit_identical() {
        let z = noisy(64, 70, 6, 0.5, 1.0);
        let noise = NoiseConfig::new(4.0).build();
        let o = FilterOptions::default();
        assert_eq!(lee2020_filter(&ADAPTIVE9, &z, None, 64, 70, &noise, &o), lee2020_filter_par(&ADAPTIVE9, &z, None, 64, 70, &noise, &o));
        assert_eq!(lee2020_filter(&ADAPTIVE11, &z, None, 64, 70, &noise, &o), lee2020_filter_par(&ADAPTIVE11, &z, None, 64, 70, &noise, &o));
    }
}
