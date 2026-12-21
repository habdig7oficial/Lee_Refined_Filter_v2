//! [`WindowSet`]: everything the window-selection pipeline needs from a model, so the same
//! stages ([`coarse`](super::coarse), [`refine`](super::refine), [`select`](super::select)) and
//! backends (single, rayon, native GPU, Burn) run any window set.
//!
//! Two implementations:
//!
//! | model | windows | IDW angle |
//! |---|---|---|
//! | [`vieira`](super::vieira) ([`MaskList`]) | strips $\vert x \sin\theta - y \cos\theta \vert \le \frac{w}{2}$, bow-tie sectors | [`IdwAngle::Doubled`] |
//! | [`lee`](super::lee) ([`LeeWindows`](super::lee::LeeWindows)) | Lee et al. (2020) Figs. 1–3, extracted from the paper | [`IdwAngle::Literal`] |
//!
//! # What a window set provides
//!
//! * $m$ directional windows $S\_q$, $q \in [0, m)$, in an $N \times N$ neighbourhood, plus the
//!   omnidirectional $\Omega$ at index $q\_\Omega = m$ ([`iter_win`](WindowSet::iter_win),
//!   [`len`](WindowSet::len));
//! * 4 preprocessing windows $K\_s$ ([`pre_iter`](WindowSet::pre_iter)), their angles $\gamma\_s$
//!   (what the IDW averages, [`pre_angle`](WindowSet::pre_angle)) and their initial directional
//!   windows $q\_0(s)$ ([`pre_window`](WindowSet::pre_window));
//! * the union of the $K\_s$ and $\Omega$ grouped into [`Atoms`] (see
//!   [`coarse`](super::coarse)): each point read once per centre;
//! * the IDW weights $c\_{ck}$ (eq. 10) with $c\_{cc} = 0$ ([`idw`](WindowSet::idw)).
//!
//! # Angles
//!
//! [`angle`](WindowSet::angle) and [`pre_angle`](WindowSet::pre_angle) are in the model's own
//! convention, the one its IDW averages in. The two models differ: vieira measures $\theta$ in
//! $(x, \text{row})$ coordinates (clockwise on screen), the paper counter-clockwise on screen
//! ($y$ up). This matters for the literal IDW, which is not invariant under
//! $\gamma \mapsto \pi - \gamma$ ($e^{j0} = 1$ but $e^{j\pi} = -1$). To compare models,
//! [`screen_angle`](WindowSet::screen_angle) gives every window's direction in one convention:
//! counter-clockwise on screen, in $[0, \pi)$.

use core::ops::AddAssign;
use ndarray::{ArrayBase, Data, Ix2};
use num_complex::Complex64;
use num_traits::Zero;

use super::vieira::{MaskList, Point, Window, ATOM_STARTS, PRE_WINDOWS};

/// How the IDW (eq. 9) averages the window angles $\gamma\_k$ of the neighbours.
///
/// * [`Literal`](IdwAngle::Literal): eq. 9 as printed,
///   $e^{j\hat\gamma} \propto \sum\_k w\_{ck}\\, e^{j\gamma\_k}$; $q^\*$ is the window whose angle
///   is closest to $\hat\gamma$ on $[0, \pi)$, without wrapping:
///   $q^\* = \min\big(\operatorname{round}(\hat\gamma\\, m / \pi),\ m - 1\big)$.
///   Directions near $0$ and near $\pi$ (the same axis) cancel instead of agreeing.
/// * [`Doubled`](IdwAngle::Doubled): the mean of axial data, $\sum\_k w\_{ck}\\, e^{j2\gamma\_k}$
///   and $\hat\gamma = \frac12 \arg$; $q^\* = \operatorname{round}(\hat\gamma\\, m / \pi) \bmod m$.
///   See [`refine`](super::refine).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum IdwAngle {
    /// Eq. 9 as printed (the paper; default of [`lee`](super::lee)).
    Literal,
    /// Doubled angle (default of [`vieira`](super::vieira)).
    #[default]
    Doubled,
}

impl IdwAngle {
    /// $k$ in $e^{jk\gamma}$: $1$ (literal) or $2$ (doubled).
    pub const fn factor(self) -> f64 {
        match self {
            Self::Literal => 1.0,
            Self::Doubled => 2.0,
        }
    }
}

/// The union of the 4 preprocessing windows and $\Omega$, grouped by membership mask: atom
/// $a \in [1, 32)$ (bit $s$ = in $K\_s$, bit 4 = in $\Omega$) is
/// `points[start[a]..start[a + 1]]`. See [`coarse`](super::coarse).
#[derive(Clone, Copy, Debug)]
pub struct Atoms<'a> {
    /// The points, atom after atom (row-major inside an atom).
    pub points: &'a [Point<i8>],
    /// [`ATOM_STARTS`] $= 33$ start offsets.
    pub start: &'a [u16],
}

impl<'a> Atoms<'a> {
    /// Checks the start table: [`ATOM_STARTS`] entries, non-decreasing, ending at the number of
    /// points.
    pub const fn new(points: &'a [Point<i8>], start: &'a [u16]) -> Self {
        assert!(start.len() == ATOM_STARTS, "atom start table must have 33 entries");
        let mut a = 1;
        while a < ATOM_STARTS {
            assert!(start[a - 1] <= start[a], "atom starts must be non-decreasing");
            a += 1;
        }
        assert!(start[ATOM_STARTS - 1] as usize == points.len(), "atom table does not match its points");
        Self { points, start }
    }

    /// Visit atom $a$.
    #[inline]
    pub fn iter_atom(&self, a: usize, mut f: impl FnMut(i32, i32)) {
        for &(dx, dy) in &self.points[self.start[a] as usize..self.start[a + 1] as usize] {
            f(dx as i32, dy as i32);
        }
    }

    /// Distinct points read per centre, $U$.
    pub const fn len(&self) -> usize {
        self.points.len()
    }

    /// Whether the union is empty.
    pub const fn is_empty(&self) -> bool {
        self.points.is_empty()
    }
}

/// How the MMSE stage ([`mmse`](super::mmse)) picks the strip it averages over, per centre:
/// a table indexed by the noise limit $\psi\_\xi$ and the local fringe rate $\hat k$
/// ([`fringe`](super::fringe)).
///
/// $$i = \mathrm{table}\big[b\_\psi (n\_k + 1) + b\_k\big], \quad
///   b\_\psi = \\#\\{\text{psi edges} \le \psi\_\xi\\},\quad b\_k = \\#\\{\text{k edges} \le \hat k\\},$$
///
/// and the MMSE averages strip $q$ of width `widths[i]` (window sets with a rule provide them,
/// [`WindowSet::iter_strip`]). With no edges the table has one entry: a fixed width.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StripRule<'a> {
    /// Strip width $w$ of each candidate index.
    pub widths: &'a [f64],
    /// Increasing bin edges of $\psi\_\xi$ (rad).
    pub psi_edges: &'a [f64],
    /// Increasing bin edges of $\hat k$ (rad/px).
    pub k_edges: &'a [f64],
    /// $(n\_\psi + 1)(n\_k + 1)$ candidate indices, row-major in $b\_\psi$.
    pub table: &'a [u8],
}

impl StripRule<'_> {
    /// Whether the rule reads $\hat k$ (so the stage must compute the fringe rate).
    pub const fn uses_fringe_rate(&self) -> bool {
        !self.k_edges.is_empty()
    }

    /// Candidate index for $(\psi\_\xi, \hat k)$.
    #[inline(always)]
    pub fn pick(&self, psi_xi: f64, k: f64) -> usize {
        let bp = self.psi_edges.iter().filter(|&&e| e <= psi_xi).count();
        let bk = self.k_edges.iter().filter(|&&e| e <= k).count();
        self.table[bp * (self.k_edges.len() + 1) + bk] as usize
    }

    /// Checks the shape: table size, increasing edges, indices in range.
    pub const fn check(&self) {
        assert!(self.table.len() == (self.psi_edges.len() + 1) * (self.k_edges.len() + 1), "strip table has the wrong size");
        let mut i = 0;
        while i < self.table.len() {
            assert!((self.table[i] as usize) < self.widths.len(), "strip table index out of range");
            i += 1;
        }
        let mut i = 1;
        while i < self.psi_edges.len() {
            assert!(self.psi_edges[i - 1] < self.psi_edges[i], "psi edges must increase");
            i += 1;
        }
        let mut i = 1;
        while i < self.k_edges.len() {
            assert!(self.k_edges[i - 1] < self.k_edges[i], "k edges must increase");
            i += 1;
        }
    }
}

/// A set of windows the pipeline can run on. See the [module docs](self).
///
/// All offsets $(\Delta x, \Delta y)$ ($\Delta y$ = row offset) lie in $[-e, e]^2$,
/// $e = \lfloor N/2 \rfloor$, $N$ = [`SIDE`](Self::SIDE): the interior centres of an image, those
/// visited by `sar_filter`, are the ones whose $N \times N$ neighbourhood fits.
pub trait WindowSet: Sync {
    /// $N$ of the $N \times N$ neighbourhood: directional windows, interior and IDW.
    const SIDE: usize;
    /// $m$, the number of directional windows; $\Omega$ is window $m$.
    const NUM_WINDOWS: usize;
    /// Short name, for reports.
    const NAME: &'static str;

    /// IDW averaging used by `refine` (and every backend).
    fn idw_angle(&self) -> IdwAngle;
    /// Angle $\theta\_q$ of directional window $q$ in the model's own convention.
    fn angle(&self, q: usize) -> f64;
    /// Direction of window $q$ counter-clockwise on screen ($y$ up), in $[0, \pi)$.
    fn screen_angle(&self, q: usize) -> f64;
    /// Visit the offsets of window $q \in [0, m]$ ($q = m$: $\Omega$).
    fn iter_win(&self, q: usize, f: impl FnMut(i32, i32));
    /// $\vert S\_q \vert$, or $\vert \Omega \vert$ for $q = m$.
    fn len(&self, q: usize) -> usize;
    /// Visit the offsets of preprocessing window $s \in [0, 4)$.
    fn pre_iter(&self, s: usize, f: impl FnMut(i32, i32));
    /// $\vert K\_s \vert$.
    fn pre_len(&self, s: usize) -> usize;
    /// $\gamma\_s$, the window angle a centre gets from preprocessing window $s$ (averaged by the
    /// IDW), in the model's convention.
    fn pre_angle(&self, s: usize) -> f64;
    /// Initial directional window $q\_0(s)$ of a centre whose best preprocessing window is $s$.
    fn pre_window(&self, s: usize) -> usize;
    /// The union of the $K\_s$ and $\Omega$ as [`Atoms`].
    fn atoms(&self) -> Atoms<'_>;
    /// IDW table $T\_{idw}(r^2)$, $r^2 = \Delta x^2 + \Delta y^2 \in [0, 2e^2]$, $T\_{idw}(0) = 0$.
    fn idw_table(&self) -> &[f64];

    /// The MMSE's strip-width rule, or `None` (default): the MMSE averages the selection's own
    /// window $\hat q$.
    #[inline(always)]
    fn strip_rule(&self) -> Option<&StripRule<'_>> {
        None
    }
    /// Visit the MMSE strip $q < m$ of candidate width `wi` of [`strip_rule`](Self::strip_rule)
    /// (default: the selection's window $q$).
    #[inline(always)]
    fn iter_strip(&self, wi: usize, q: usize, f: impl FnMut(i32, i32)) {
        let _ = wi;
        self.iter_win(q, f)
    }

    /// IDW weight $c\_{ck}$ of offset $(\Delta x, \Delta y)$ (eq. 10), $0$ at the centre.
    #[inline(always)]
    fn idw(&self, dx: i32, dy: i32) -> f64 {
        self.idw_table()[(dx * dx + dy * dy) as usize]
    }

    /// Index of $\Omega$, $m$.
    #[inline(always)]
    fn omni(&self) -> usize {
        Self::NUM_WINDOWS
    }

    /// $m$.
    #[inline(always)]
    fn num_windows(&self) -> usize {
        Self::NUM_WINDOWS
    }

    /// $e^{jk\gamma\_s}$ of the 4 preprocessing windows, $k$ = [`IdwAngle::factor`] of `mode`.
    fn sector_phasors(&self, mode: IdwAngle) -> [Complex64; PRE_WINDOWS] {
        std::array::from_fn(|s| Complex64::from_polar(1.0, mode.factor() * self.pre_angle(s)))
    }

    /// Output shape $(R - 2e,\ C - 2e)$ for an $R \times C$ image (0 if it is smaller).
    #[inline(always)]
    fn interior(rows: usize, cols: usize) -> (usize, usize)
    where
        Self: Sized,
    {
        let e = Self::SIDE / 2;
        (rows.saturating_sub(2 * e), cols.saturating_sub(2 * e))
    }

    /// Whether the $N \times N$ neighbourhood of column `i`, row `j` fits a `(rows, cols)` image.
    #[inline(always)]
    fn fits((rows, cols): (usize, usize), i: usize, j: usize) -> bool
    where
        Self: Sized,
    {
        let e = Self::SIDE / 2;
        i >= e && j >= e && i + e < cols && j + e < rows
    }

    /// $\sum\_{(\Delta x, \Delta y) \in S\_q} \mathrm{img}(j + \Delta y,\ i + \Delta x)$ with no bounds
    /// check per point.
    ///
    /// # Safety
    ///
    /// The $N \times N$ neighbourhood of $(i, j)$ must lie inside `img` ([`fits`](Self::fits)).
    #[inline(always)]
    unsafe fn sum_at_unchecked<A, S>(&self, q: usize, img: &ArrayBase<S, Ix2>, i: usize, j: usize) -> A
    where
        Self: Sized,
        A: Copy + Zero + AddAssign,
        S: Data<Elem = A>,
    {
        debug_assert!(Self::fits(img.dim(), i, j), "window centred at ({i}, {j}) leaves the image");
        let mut acc = A::zero();
        self.iter_win(q, |dx, dy| {
            let (px, py) = (i.wrapping_add_signed(dx as isize), j.wrapping_add_signed(dy as isize));
            // SAFETY: $\vert \Delta x \vert, \vert \Delta y \vert \le e$ and the caller guarantees the fit.
            acc += unsafe { *img.uget((py, px)) };
        });
        acc
    }
}

// ---------------------------------------------------------------------------
// vieira
// ---------------------------------------------------------------------------

impl<const N: usize, const PP: usize> WindowSet for MaskList<N, PP> {
    const SIDE: usize = N;
    const NUM_WINDOWS: usize = super::vieira::geometry::total_windows(N);
    const NAME: &'static str = "vieira";

    #[inline(always)]
    fn idw_angle(&self) -> IdwAngle {
        IdwAngle::Doubled
    }
    #[inline(always)]
    fn angle(&self, q: usize) -> f64 {
        MaskList::angle(self, q)
    }
    /// $\theta\_q$ is measured in $(x, \text{row})$ coordinates, i.e. clockwise on screen:
    /// $(\pi - \theta\_q) \bmod \pi$.
    fn screen_angle(&self, q: usize) -> f64 {
        if q == 0 { 0.0 } else { core::f64::consts::PI - MaskList::angle(self, q) }
    }
    #[inline(always)]
    fn iter_win(&self, q: usize, f: impl FnMut(i32, i32)) {
        MaskList::iter_win(self, q, f)
    }
    #[inline(always)]
    fn len(&self, q: usize) -> usize {
        MaskList::len(self, q)
    }
    #[inline(always)]
    fn pre_iter(&self, s: usize, f: impl FnMut(i32, i32)) {
        self.pre.iter_win(s, f)
    }
    #[inline(always)]
    fn pre_len(&self, s: usize) -> usize {
        self.pre.len(s)
    }
    /// The angle of the sector-centre window, $\gamma\_s = \theta\_{q\_0(s)}$: a neighbourhood
    /// voting for one sector reproduces $q\_0$ exactly.
    #[inline(always)]
    fn pre_angle(&self, s: usize) -> f64 {
        MaskList::angle(self, self.pre.sector_center_window(s))
    }
    #[inline(always)]
    fn pre_window(&self, s: usize) -> usize {
        self.pre.sector_center_window(s)
    }
    #[inline(always)]
    fn atoms(&self) -> Atoms<'_> {
        self.pre.atoms()
    }
    #[inline(always)]
    fn idw_table(&self) -> &[f64] {
        MaskList::idw_table(self)
    }
}

/// Delegates to the [`MaskList`] (so `&WINDOW11X11` can be passed directly).
impl<const N: usize, const PP: usize> WindowSet for Window<N, PP> {
    const SIDE: usize = N;
    const NUM_WINDOWS: usize = <MaskList<N, PP> as WindowSet>::NUM_WINDOWS;
    const NAME: &'static str = "vieira";

    #[inline(always)]
    fn idw_angle(&self) -> IdwAngle {
        WindowSet::idw_angle(&**self)
    }
    #[inline(always)]
    fn angle(&self, q: usize) -> f64 {
        WindowSet::angle(&**self, q)
    }
    fn screen_angle(&self, q: usize) -> f64 {
        WindowSet::screen_angle(&**self, q)
    }
    #[inline(always)]
    fn iter_win(&self, q: usize, f: impl FnMut(i32, i32)) {
        WindowSet::iter_win(&**self, q, f)
    }
    #[inline(always)]
    fn len(&self, q: usize) -> usize {
        WindowSet::len(&**self, q)
    }
    #[inline(always)]
    fn pre_iter(&self, s: usize, f: impl FnMut(i32, i32)) {
        WindowSet::pre_iter(&**self, s, f)
    }
    #[inline(always)]
    fn pre_len(&self, s: usize) -> usize {
        WindowSet::pre_len(&**self, s)
    }
    #[inline(always)]
    fn pre_angle(&self, s: usize) -> f64 {
        WindowSet::pre_angle(&**self, s)
    }
    #[inline(always)]
    fn pre_window(&self, s: usize) -> usize {
        WindowSet::pre_window(&**self, s)
    }
    #[inline(always)]
    fn atoms(&self) -> Atoms<'_> {
        WindowSet::atoms(&**self)
    }
    #[inline(always)]
    fn idw_table(&self) -> &[f64] {
        WindowSet::idw_table(&**self)
    }
    #[inline(always)]
    fn strip_rule(&self) -> Option<&StripRule<'_>> {
        WindowSet::strip_rule(&**self)
    }
    #[inline(always)]
    fn iter_strip(&self, wi: usize, q: usize, f: impl FnMut(i32, i32)) {
        WindowSet::iter_strip(&**self, wi, q, f)
    }
}

// ---------------------------------------------------------------------------
// IDW override
// ---------------------------------------------------------------------------

/// A window set with its IDW averaging replaced: `WithIdw::new(&LEE2020, IdwAngle::Doubled)`
/// runs the paper's windows with the doubled angle (and the other way round). Everything else
/// is delegated.
#[derive(Clone, Copy)]
pub struct WithIdw<'a, W: WindowSet> {
    /// The underlying window set.
    pub windows: &'a W,
    /// The IDW averaging to use.
    pub idw: IdwAngle,
}

impl<'a, W: WindowSet> WithIdw<'a, W> {
    pub const fn new(windows: &'a W, idw: IdwAngle) -> Self {
        Self { windows, idw }
    }
}

impl<W: WindowSet> WindowSet for WithIdw<'_, W> {
    const SIDE: usize = W::SIDE;
    const NUM_WINDOWS: usize = W::NUM_WINDOWS;
    const NAME: &'static str = W::NAME;

    #[inline(always)]
    fn idw_angle(&self) -> IdwAngle {
        self.idw
    }
    #[inline(always)]
    fn angle(&self, q: usize) -> f64 {
        self.windows.angle(q)
    }
    fn screen_angle(&self, q: usize) -> f64 {
        self.windows.screen_angle(q)
    }
    #[inline(always)]
    fn iter_win(&self, q: usize, f: impl FnMut(i32, i32)) {
        self.windows.iter_win(q, f)
    }
    #[inline(always)]
    fn len(&self, q: usize) -> usize {
        self.windows.len(q)
    }
    #[inline(always)]
    fn pre_iter(&self, s: usize, f: impl FnMut(i32, i32)) {
        self.windows.pre_iter(s, f)
    }
    #[inline(always)]
    fn pre_len(&self, s: usize) -> usize {
        self.windows.pre_len(s)
    }
    #[inline(always)]
    fn pre_angle(&self, s: usize) -> f64 {
        self.windows.pre_angle(s)
    }
    #[inline(always)]
    fn pre_window(&self, s: usize) -> usize {
        self.windows.pre_window(s)
    }
    #[inline(always)]
    fn atoms(&self) -> Atoms<'_> {
        self.windows.atoms()
    }
    #[inline(always)]
    fn idw_table(&self) -> &[f64] {
        self.windows.idw_table()
    }
    #[inline(always)]
    fn strip_rule(&self) -> Option<&StripRule<'_>> {
        self.windows.strip_rule()
    }
    #[inline(always)]
    fn iter_strip(&self, wi: usize, q: usize, f: impl FnMut(i32, i32)) {
        self.windows.iter_strip(wi, q, f)
    }
}
