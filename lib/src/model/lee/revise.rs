//! Revised centre estimate (Chao et al. 2012 / Lee et al. 2020, Sec. II-B), for a $K \times K$
//! window and a pluggable sorting algorithm.
//!
//! Under heavy noise the centre pixel may be too corrupted to serve as the reference of the sigma
//! range. It is tested against its neighbourhood and replaced by a robust mean when it is an
//! outlier.
//!
//! # Algorithm (window of $n = K^2$ pixels, trim $t$)
//!
//! 1. **Unwrap around the centre** $\psi\_c$: $\tilde\psi\_k = \psi\_c + \operatorname{wrap}(\psi\_k - \psi\_c)$, with
//!    $\operatorname{wrap}(x) = x - 2\pi\operatorname{round}\big(\frac{x}{2\pi}\big) \in [-\pi, \pi]$, so the window is
//!    continuous around $\psi\_c$ (the papers' "phase unwrapping within the window").
//! 2. **Sort**: $\tilde\psi\_{(1)} \le \dots \le \tilde\psi\_{(n)}$.
//! 3. **Singular centre**: if $\psi\_c < \tilde\psi\_{(t+1)}$ or $\psi\_c > \tilde\psi\_{(n-t)}$, replace it by the
//!    trimmed mean
//!    $$\hat\psi\_c = \operatorname{wrap}\Big(\frac{1}{n-2t}\sum\_{i=t+1}^{n-t}\tilde\psi\_{(i)}\Big);$$
//!    otherwise $\psi\_c$ is kept.
//!
//! # Limits of unwrapping around the centre
//!
//! The unwrap folds every value into $[\psi\_c - \pi, \psi\_c + \pi]$. That is the papers' method,
//! and it works when the true phase varies by well under $2\pi$ across the window. Two
//! consequences (tested in `centre_relative_unwrap_limits`):
//!
//! * **Large windows on steep fringes are never revised.** Once the window spans about $2\pi$ of
//!   phase (fringe rate $\times K \gtrsim 2\pi$), the folded values fill the whole interval evenly
//!   around $\psi\_c$, so the centre is always near the median and never outside the kept range. With
//!   a 0.5 rad/px fringe rate: 23 % of the pixels are revised at $K = 3$, 6 % at $K = 5$, and none at
//!   $K = 7$ or $9$. Larger $K$ is only meaningful for gentle fringes, which is presumably why the
//!   papers use $3 \times 3$.
//! * **A centre about $\pi$ away from a uniform neighbourhood is not detected.** The neighbours
//!   fold to both $\psi\_c + \pi$ and $\psi\_c - \pi$, and the centre sits between the two groups.
//!   Unwrapping around the circular mean of the window instead would detect it; that would be a
//!   deviation from the papers, so it is not done.
//!
//! For $K = 3$, $t = 2$ this is the papers' rule: replace $\psi\_c$ by
//! $(\psi\_{(3)} + \dots + \psi\_{(7)})/5$ if it falls outside $[\psi\_{(3)}, \psi\_{(7)}]$.
//!
//! **Trim for other $K$** (user decision): $t = \lfloor n/4 \rfloor$, the interquartile range
//! ($t = 2, 6, 12, 20, 30$ for $K = 3, 5, 7, 9, 11$), overridable per call ([`default_trim`]).
//!
//! # Templates
//!
//! The window side $K$ and $n = K^2$ are const generics (`N` is passed explicitly and checked
//! against `K * K` at compile time: an expression like `[f64; K * K]` in a public signature breaks
//! downstream crates under `generic_const_exprs`). The sorter is a type parameter implementing
//! [`Sorter`], so every combination is monomorphised: no runtime dispatch, and the window
//! lives in a stack array `[f64; N]`.
//!
//! | sorter | algorithm | cost | why it is here |
//! |---|---|---|---|
//! | [`StdSort`] | Rust's default `slice::sort` (stable, driftsort) | $O(n\log n)$ | the baseline |
//! | [`StdUnstable`] | `slice::sort_unstable` (ipnsort, pdqsort family) | $O(n\log n)$ | usually faster than stable |
//! | [`Insertion`] | insertion sort | $O(n^2)$, tiny constants | the classic winner for $n \lesssim 16$ |
//! | [`Network`] | Batcher odd–even merge sorting network, built at compile time | $O(n\log^2 n)$ comparators | branch-free, fully unrollable; the natural choice on a GPU |
//! | [`Select`] | two quickselects (`select_nth_unstable`) + sum of the middle | $O(n)$ | the papers only need two ranks and a sum, not a full sort |
//!
//! The four full sorts give bit-identical results (same sorted array, summed in order).
//! [`Select`] sums the kept values in partition order, so it agrees only up to rounding
//! ($\lesssim 10^{-15}$).
//!
//! # Which sorter is fastest
//!
//! Whole revision of a 1024² noisy-fringe image, one thread, Apple silicon (`cargo bench -p app
//! --bench revise`), ms:
//!
//! | sorter | 3×3 | 5×5 | 7×7 | 9×9 | 11×11 |
//! |---|---|---|---|---|---|
//! | [`StdSort`] (Rust default) | 66.0 | 172.6 | 503.7 | 700.8 | 1110.6 |
//! | [`StdUnstable`] | 64.6 | 155.9 | 345.0 | 618.7 | 978.5 |
//! | [`Insertion`] | 74.0 | 224.2 | 588.8 | 1241.1 | 2265.9 |
//! | [`Network`] | **56.3** | **109.2** | **254.7** | 533.1 | 754.4 |
//! | [`Select`] | 80.9 | 208.3 | 317.1 | **414.9** | **540.8** |
//! | rayon, [`Network`] | 8.6 | **16.8** | **39.1** | **82.1** | **118.6** |
//! | rayon, [`StdSort`] | 8.5 | 24.5 | 66.2 | 95.3 | 147.5 |
//!
//! The network is fastest up to $7 \times 7$ ([`DefaultSorter`]); from $9 \times 9$ the $O(n)$
//! [`Select`] wins, since only two ranks and a sum are needed. With rayon the $3 \times 3$ revision
//! takes 8.6 ms (network or `std`). Measured per window in isolation (1024 random windows) the
//! ranking at $n = 9$ differs (insertion and `std` about 13 µs, network 34 µs), so the defaults
//! follow the full-kernel numbers above, which are what the filter pays.
//!
//! # How often the centre is revised
//!
//! The window is unwrapped around the centre, so the share of revised centres depends on the
//! noise. With $n = K^2$ and $t$ the trim:
//!
//! * **moderate i.i.d. noise** (spread well below $\pi$): the centre's rank is uniform, so it is
//!   revised with probability $\frac{2t}{n}$ ($\frac49$ for $3 \times 3$, $\frac{12}{25}$ for
//!   $5 \times 5$);
//! * **uniform phase:** every neighbour lies below the centre with probability $\frac12$, the rank
//!   is $1 + B$ with $B \sim \mathrm{Bin}(n - 1, \frac12)$, and the probability is
//!   $2 P(B \le t - 1)$ (7.0 % for $3 \times 3$, 0.66 % for $5 \times 5$);
//! * **a noise-free linear ramp:** the centre is the median and is never revised.
//!
//! All three are reproduced by `scripts/revise_check.py` to within 0.05 points. The real images
//! (`phi_raster_noisy`, a `swiss_alps` crop) revise 38–41 %, close to the moderate-noise value:
//! the rule acts as a robust local smoother, not as a detector of rare outliers. Maps:
//! `docs/revise/`.
//!
//! On the GPU (Step 5) the [`Network`] is the variant to port: a fixed sequence of min/max
//! operations, no data-dependent branches.

use core::f64::consts::PI;
use ndarray::{Array2, ArrayBase, ArrayView2, Data, Ix2};
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::Cancelled;

/// $\operatorname{wrap}(x) = x - 2\pi\operatorname{round}(x / 2\pi)$, into $[-\pi, \pi]$.
#[inline(always)]
pub fn wrap(x: f64) -> f64 {
    x - 2.0 * PI * (x / (2.0 * PI)).round()
}

/// Default trim $t = \lfloor n/4 \rfloor$ (interquartile range; $2$ for $3 \times 3$).
pub const fn default_trim(n: usize) -> usize {
    n / 4
}

/// The kept range of the sorted window: $\tilde\psi\_{(t+1)}$, $\tilde\psi\_{(n-t)}$ and the sum of
/// $\tilde\psi\_{(t+1)} \ldots \tilde\psi\_{(n-t)}$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Trimmed {
    pub lo: f64,
    pub hi: f64,
    pub sum: f64,
}

/// A sorting strategy for the window values (no NaN; `f64::total_cmp` order).
pub trait Sorter {
    /// Name used by the benchmarks and the Python binding.
    const NAME: &'static str;
    /// Whether [`Sorter::sort`] really sorts (false for [`Select`], which only partitions).
    const FULL_SORT: bool = true;

    /// Sorts `v` ascending.
    fn sort<const N: usize>(v: &mut [f64; N]);

    /// Ranks $t+1$ and $n-t$ and the sum between them. Default: full sort, then sum in order.
    #[inline(always)]
    fn trimmed<const N: usize>(v: &mut [f64; N], t: usize) -> Trimmed {
        Self::sort(v);
        Trimmed { lo: v[t], hi: v[N - 1 - t], sum: v[t..N - t].iter().sum() }
    }
}

/// Rust's default sort, `slice::sort_by(f64::total_cmp)` (stable; driftsort).
pub struct StdSort;
impl Sorter for StdSort {
    const NAME: &'static str = "std";
    #[inline(always)]
    fn sort<const N: usize>(v: &mut [f64; N]) {
        v.sort_by(f64::total_cmp);
    }
}

/// `slice::sort_unstable_by(f64::total_cmp)` (ipnsort).
pub struct StdUnstable;
impl Sorter for StdUnstable {
    const NAME: &'static str = "std_unstable";
    #[inline(always)]
    fn sort<const N: usize>(v: &mut [f64; N]) {
        v.sort_unstable_by(f64::total_cmp);
    }
}

/// Insertion sort.
pub struct Insertion;
impl Sorter for Insertion {
    const NAME: &'static str = "insertion";
    #[inline(always)]
    fn sort<const N: usize>(v: &mut [f64; N]) {
        for i in 1..N {
            let x = v[i];
            let mut j = i;
            while j > 0 && v[j - 1] > x {
                v[j] = v[j - 1];
                j -= 1;
            }
            v[j] = x;
        }
    }
}

/// Largest number of comparators of a Batcher network for $N \le 128$ (that of $N = 128$).
const MAX_COMPARATORS: usize = 1471;

/// Batcher odd–even merge sort comparators for $n$ inputs, built for the next power of two
/// $P \ge n$ and keeping only the comparators with both indices $< n$. That is valid: padding
/// the input with $+\infty$ at positions $\ge n$, a comparator $(i, j)$ with $j \ge n$ never moves
/// anything, and the padding stays at the end.
pub const fn batcher(n: usize) -> ([(u8, u8); MAX_COMPARATORS], usize) {
    assert!(n >= 1 && n <= 128, "network sizes 1..=128");
    let mut p2 = 1;
    while p2 < n {
        p2 *= 2;
    }
    let mut out = [(0u8, 0u8); MAX_COMPARATORS];
    let mut c = 0;
    let mut p = 1;
    while p < p2 {
        let mut k = p;
        while k >= 1 {
            let mut j = k % p;
            while j + k < p2 {
                let mut i = 0;
                while i < k && i + j + k < p2 {
                    if (i + j) / (2 * p) == (i + j + k) / (2 * p) && i + j + k < n {
                        out[c] = ((i + j) as u8, (i + j + k) as u8);
                        c += 1;
                    }
                    i += 1;
                }
                j += 2 * k;
            }
            k /= 2;
        }
        p *= 2;
    }
    (out, c)
}

/// The network of size `N`, evaluated once at compile time per `N`.
/// The best known 9-input sorting network (25 comparators, 7 layers; Batcher's has 28), from
/// Knuth, *TAOCP* vol. 3, §5.3.4, as listed by B. Dobbelaere, "SorterHunter". Checked by the
/// 0-1 principle in the tests.
const NET9: [(u8, u8); 25] = [
    (0, 3), (1, 7), (2, 5), (4, 8),
    (0, 7), (2, 4), (3, 8), (5, 6),
    (0, 2), (1, 3), (4, 5), (7, 8),
    (1, 4), (3, 6), (5, 7),
    (0, 1), (2, 4), (3, 5), (6, 8),
    (2, 3), (4, 5), (6, 7),
    (1, 2), (3, 4), (5, 6),
];

/// The comparators used for $n$ inputs: `NET9` for $n = 9$ (the $3 \times 3$ revision), else
/// [`batcher`]. Any correct network gives the same sorted values, so the choice does not change
/// results.
pub const fn network(n: usize) -> ([(u8, u8); MAX_COMPARATORS], usize) {
    if n == 9 {
        let mut out = [(0u8, 0u8); MAX_COMPARATORS];
        let mut i = 0;
        while i < NET9.len() {
            out[i] = NET9[i];
            i += 1;
        }
        (out, NET9.len())
    } else {
        batcher(n)
    }
}

struct Net<const N: usize>;
impl<const N: usize> Net<N> {
    const C: ([(u8, u8); MAX_COMPARATORS], usize) = network(N);
}

/// Batcher odd–even merge sorting network, branchless compare-exchange (`min` / `max`).
pub struct Network;
impl Sorter for Network {
    const NAME: &'static str = "network";
    #[inline(always)]
    fn sort<const N: usize>(v: &mut [f64; N]) {
        let (cs, len) = &Net::<N>::C;
        for &(a, b) in &cs[..*len] {
            let (a, b) = (a as usize, b as usize);
            let (x, y) = (v[a], v[b]);
            v[a] = x.min(y);
            v[b] = x.max(y);
        }
    }
}

/// Two quickselects place ranks $t+1$ and $n-t$; the values between them are summed unsorted.
pub struct Select;
impl Sorter for Select {
    const NAME: &'static str = "select";
    const FULL_SORT: bool = false;
    #[inline(always)]
    fn sort<const N: usize>(v: &mut [f64; N]) {
        v.sort_unstable_by(f64::total_cmp);
    }
    #[inline(always)]
    fn trimmed<const N: usize>(v: &mut [f64; N], t: usize) -> Trimmed {
        let hi_idx = N - 1 - t;
        v.select_nth_unstable_by(t, f64::total_cmp);
        if hi_idx > t {
            // ranks > t are all in v[t+1..]: place rank n-1-t among them
            v[t + 1..].select_nth_unstable_by(hi_idx - t - 1, f64::total_cmp);
        }
        Trimmed { lo: v[t], hi: v[hi_idx], sum: v[t..=hi_idx].iter().sum() }
    }
}

/// Checks the template parameters at compile time.
struct Shape<const K: usize, const N: usize>;
impl<const K: usize, const N: usize> Shape<K, N> {
    const OK: () = assert!(N == K * K && K % 2 == 1 && N <= 128, "N must be K * K, K odd, N <= 128");
}

/// Default sorter for the papers' $3 \times 3$ window: the fastest in the full revision (see the
/// measurements in the module docs). For $K \ge 9$ use [`Select`].
pub type DefaultSorter = Network;

/// Revised centre at column `i`, row `j` of `psi` (phases in $(-\pi, \pi]$): the new value and
/// whether it was replaced. `trim` is $t$ (see [`default_trim`]).
///
/// # Panics
///
/// If the $K \times K$ window does not fit in `psi`, or $2t \ge n$.
#[inline]
pub fn revise_at<const K: usize, const N: usize, S: Sorter, D: Data<Elem = f64>>(
    psi: &ArrayBase<D, Ix2>,
    i: usize,
    j: usize,
    trim: usize,
) -> (f64, bool) {
    let () = Shape::<K, N>::OK;
    let r = K / 2;
    let (rows, cols) = psi.dim();
    assert!(i >= r && j >= r && i + r < cols && j + r < rows, "window centred at ({i}, {j}) leaves the image");
    assert!(2 * trim < N, "trim {trim} leaves no value of {N}");
    let c = psi[(j, i)];
    let mut v = [0.0f64; N];
    let mut k = 0;
    for y in j - r..=j + r {
        for x in i - r..=i + r {
            // SAFETY: the window was checked to fit above.
            v[k] = c + wrap(unsafe { *psi.uget((y, x)) } - c);
            k += 1;
        }
    }
    let tr = S::trimmed(&mut v, trim);
    if c < tr.lo || c > tr.hi {
        let m = wrap(tr.sum / (N - 2 * trim) as f64);
        // wrap gives [-pi, pi]; keep the phase convention (-pi, pi]
        (if m <= -PI { m + 2.0 * PI } else { m }, true)
    } else {
        (c, false)
    }
}

/// Revised phase and replacement mask for every centre whose $K \times K$ window fits:
/// shapes $(R - 2r, C - 2r)$, $r = \lfloor K/2 \rfloor$, element $[a, b]$ at pixel $(a + r, b + r)$.
pub type Revised = (Array2<f64>, Array2<bool>);

/// Sequential revision of the whole image ([`revise_at`] at every centre); `trim = None` uses
/// [`default_trim`].
pub fn revise_all<const K: usize, const N: usize, S: Sorter>(psi: ArrayView2<f64>, trim: Option<usize>) -> Revised {
    revise_all_cancellable::<K, N, S>(psi, trim, &AtomicBool::new(false)).unwrap()
}

/// [`revise_all`] that stops with [`Cancelled`] once `cancel` is set (checked once per row).
pub fn revise_all_cancellable<const K: usize, const N: usize, S: Sorter>(
    psi: ArrayView2<f64>,
    trim: Option<usize>,
    cancel: &AtomicBool,
) -> Result<Revised, Cancelled> {
    let (r, t) = (K / 2, trim.unwrap_or(default_trim(N)));
    let (rows, cols) = psi.dim();
    let (out_r, out_c) = (rows.saturating_sub(2 * r), cols.saturating_sub(2 * r));
    let (mut val, mut mask) = (Vec::with_capacity(out_r * out_c), Vec::with_capacity(out_r * out_c));
    for a in 0..out_r {
        if cancel.load(Ordering::Relaxed) {
            return Err(Cancelled);
        }
        for b in 0..out_c {
            let (v, m) = revise_at::<K, N, S, _>(&psi, b + r, a + r, t);
            val.push(v);
            mask.push(m);
        }
    }
    Ok((Array2::from_shape_vec((out_r, out_c), val).unwrap(), Array2::from_shape_vec((out_r, out_c), mask).unwrap()))
}

/// Parallel [`revise_all`] (rayon, one row per task), bit-identical.
pub fn revise_par<const K: usize, const N: usize, S: Sorter>(psi: ArrayView2<f64>, trim: Option<usize>) -> Revised {
    revise_par_cancellable::<K, N, S>(psi, trim, &AtomicBool::new(false)).unwrap()
}

/// [`revise_par`] that stops with [`Cancelled`] once `cancel` is set (checked before every row).
pub fn revise_par_cancellable<const K: usize, const N: usize, S: Sorter>(
    psi: ArrayView2<f64>,
    trim: Option<usize>,
    cancel: &AtomicBool,
) -> Result<Revised, Cancelled> {
    let (r, t) = (K / 2, trim.unwrap_or(default_trim(N)));
    let (rows, cols) = psi.dim();
    let (out_r, out_c) = (rows.saturating_sub(2 * r), cols.saturating_sub(2 * r));
    let mut out = vec![(0.0f64, false); out_r * out_c];
    if out_c > 0 {
        out.par_chunks_mut(out_c).enumerate().try_for_each(|(a, dst)| {
            if cancel.load(Ordering::Relaxed) {
                return Err(Cancelled);
            }
            for (b, d) in dst.iter_mut().enumerate() {
                *d = revise_at::<K, N, S, _>(&psi, b + r, a + r, t);
            }
            Ok(())
        })?;
    }
    let (val, mask): (Vec<f64>, Vec<bool>) = out.into_iter().unzip();
    Ok((Array2::from_shape_vec((out_r, out_c), val).unwrap(), Array2::from_shape_vec((out_r, out_c), mask).unwrap()))
}

/// Window sides $K$ with a compiled revision kernel ([`revise_sized`]).
pub const REVISE_SIZES: [usize; 5] = [3, 5, 7, 9, 11];

/// Revision with the side $K$ chosen at run time, using the fastest sorter measured for that
/// size: [`Network`] for $K \le 7$, [`Select`] for $K \ge 9$ (table above). `parallel` selects
/// [`revise_par_cancellable`] over [`revise_all_cancellable`]; both give the same result.
///
/// # Panics
///
/// If $K \notin$ [`REVISE_SIZES`].
pub fn revise_sized(psi: ArrayView2<f64>, k: usize, trim: Option<usize>, parallel: bool, cancel: &AtomicBool) -> Result<Revised, Cancelled> {
    macro_rules! run {
        ($k:literal, $n:literal, $s:ty) => {
            if parallel {
                revise_par_cancellable::<$k, $n, $s>(psi, trim, cancel)
            } else {
                revise_all_cancellable::<$k, $n, $s>(psi, trim, cancel)
            }
        };
    }
    match k {
        3 => run!(3, 9, Network),
        5 => run!(5, 25, Network),
        7 => run!(7, 49, Network),
        9 => run!(9, 81, Select),
        11 => run!(11, 121, Select),
        _ => panic!("revision window side must be one of {REVISE_SIZES:?}, got {k}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    /// Every full sorter sorts like `StdSort`, on random, duplicated, sorted, reversed and
    /// $\pm\pi$ inputs.
    fn sorts_like_std<const N: usize>() {
        let mut seed = N as u64;
        let mut cases: Vec<[f64; N]> = vec![
            core::array::from_fn(|_| PI * lcg(&mut seed)),
            core::array::from_fn(|k| (k % 3) as f64),
            core::array::from_fn(|k| k as f64),
            core::array::from_fn(|k| -(k as f64)),
            core::array::from_fn(|k| if k % 2 == 0 { PI } else { -PI }),
        ];
        for _ in 0..50 {
            cases.push(core::array::from_fn(|_| (4.0 * lcg(&mut seed)).round()));
        }
        for case in cases {
            let mut want = case;
            StdSort::sort(&mut want);
            for (name, got) in [
                (StdUnstable::NAME, { let mut v = case; StdUnstable::sort(&mut v); v }),
                (Insertion::NAME, { let mut v = case; Insertion::sort(&mut v); v }),
                (Network::NAME, { let mut v = case; Network::sort(&mut v); v }),
            ] {
                assert_eq!(got, want, "{name}, N = {N}");
            }
            // Select: same kept range, sum up to rounding
            let t = default_trim(N);
            let (mut a, mut b) = (case, case);
            let (x, y) = (StdSort::trimmed(&mut a, t), Select::trimmed(&mut b, t));
            assert_eq!((x.lo, x.hi), (y.lo, y.hi));
            assert!((x.sum - y.sum).abs() <= 1e-12 * x.sum.abs().max(1.0));
        }
    }

    #[test]
    fn sorters_agree() {
        sorts_like_std::<9>();
        sorts_like_std::<16>();
        sorts_like_std::<25>();
        sorts_like_std::<49>();
        sorts_like_std::<81>();
        sorts_like_std::<121>();
    }

    /// 0-1 principle: a comparator network sorts every input iff it sorts every 0/1 input.
    /// Exhaustive for N = 9 and N = 16.
    #[test]
    fn network_zero_one_principle() {
        fn all<const N: usize>() {
            for bits in 0u32..(1 << N) {
                let mut v: [f64; N] = core::array::from_fn(|k| ((bits >> k) & 1) as f64);
                Network::sort(&mut v);
                assert!(v.windows(2).all(|w| w[0] <= w[1]), "N = {N}, input {bits:b}");
            }
        }
        all::<9>();
        all::<16>();
        // comparator counts of Batcher's networks (pruned from the next power of two):
        // 9 -> 28, 16 -> 63, 128 -> 1471; `network(9)` uses the best known one, 25
        assert_eq!((batcher(9).1, batcher(16).1, batcher(128).1), (28, 63, 1471));
        assert_eq!(network(9).1, 25);
    }

    fn image(rows: usize, cols: usize, mut f: impl FnMut(f64, f64) -> f64) -> Array2<f64> {
        Array2::from_shape_fn((rows, cols), |(y, x)| wrap(f(x as f64, y as f64)))
    }

    /// The paper's 3×3 rule, written directly from its text: unwrap, sort the nine, and if
    /// $\psi_c$ is outside $[\psi_{(3)}, \psi_{(7)}]$ replace it by $(\psi_{(3)} + \dots + \psi_{(7)})/5$.
    fn paper_rule(psi: &Array2<f64>, i: usize, j: usize) -> f64 {
        let c = psi[(j, i)];
        let mut v: Vec<f64> = (0..9).map(|k| c + wrap(psi[(j + k / 3 - 1, i + k % 3 - 1)] - c)).collect();
        v.sort_by(f64::total_cmp);
        if c < v[2] || c > v[6] {
            let m = wrap(v[2..7].iter().sum::<f64>() / 5.0);
            if m <= -PI { m + 2.0 * PI } else { m }
        } else {
            c
        }
    }

    #[test]
    fn three_by_three_is_the_paper_rule() {
        let mut seed = 3;
        let psi = image(20, 23, |x, y| 0.4 * x - 0.3 * y + 1.2 * lcg(&mut seed));
        let (v, _) = revise_all::<3, 9, StdSort>(psi.view(), None);
        for ((a, b), &got) in v.indexed_iter() {
            assert_eq!(got, paper_rule(&psi, b + 1, a + 1), "({a}, {b})");
        }
    }

    #[test]
    fn theory() {
        // smooth ramp: nothing revised
        let ramp = image(15, 15, |x, y| 0.3 * x + 0.1 * y);
        let (v, m) = revise_all::<3, 9, Network>(ramp.view(), None);
        assert!(!m.iter().any(|&x| x));
        assert_eq!(v, ramp.slice(ndarray::s![1..14, 1..14]));
        // a centre outlier is replaced by the trimmed mean of its neighbourhood
        let mut spike = Array2::from_elem((5, 5), 0.5);
        spike[(2, 2)] = -2.5;
        let (val, rev) = revise_at::<3, 9, Insertion, _>(&spike, 2, 2, 2);
        assert!(rev && (val - 0.5).abs() < 1e-15);
        // an outlier elsewhere does not move a normal centre
        let mut other = Array2::from_elem((5, 5), 0.5);
        other[(1, 1)] = 3.0;
        assert_eq!(revise_at::<3, 9, Insertion, _>(&other, 2, 2, 2), (0.5, false));
        // a window straddling +-pi is continuous after the unwrap: no false revision
        let mut wrapband = Array2::from_shape_fn((5, 5), |(_, x)| wrap(PI - 0.05 + 0.03 * x as f64));
        let (_, m) = revise_all::<5, 25, StdSort>(wrapband.view(), None);
        assert!(!m[(0, 0)]);
        // ... and an outlier centre there is replaced by a value wrapped back to (-pi, pi]
        wrapband[(2, 2)] = 1.0;
        let (val, rev) = revise_at::<5, 25, StdSort, _>(&wrapband, 2, 2, default_trim(25));
        assert!(rev && val > -PI && val <= PI && val.abs() > PI - 0.1, "{val}");
    }

    /// Full sorters give bit-identical images; Select agrees to rounding; parallel == sequential;
    /// the trim override changes the result.
    #[test]
    fn images_agree_across_sorters_and_threads() {
        fn check<const K: usize, const N: usize>() {
            let mut seed = 11 + K as u64;
            // gentle fringes (0.05 rad/px) and strong noise: the window spans well under 2 pi
            // for every K, so the revision is active (see the module docs' limits)
            let psi = image(40, 37, |x, y| 0.05 * x - 0.03 * y + 1.2 * lcg(&mut seed));
            let base = revise_all::<K, N, StdSort>(psi.view(), None);
            assert_eq!(revise_all::<K, N, StdUnstable>(psi.view(), None), base);
            assert_eq!(revise_all::<K, N, Insertion>(psi.view(), None), base);
            assert_eq!(revise_all::<K, N, Network>(psi.view(), None), base);
            assert_eq!(revise_par::<K, N, Network>(psi.view(), None), base);
            let sel = revise_all::<K, N, Select>(psi.view(), None);
            assert_eq!(sel.1, base.1);
            assert!(sel.0.iter().zip(base.0.iter()).all(|(a, b)| (a - b).abs() < 1e-14));
            assert!(base.1.iter().any(|&x| x), "K = {K}: some pixel must be revised");
            let narrow = revise_all::<K, N, StdSort>(psi.view(), Some(0));
            assert!(narrow.1.iter().filter(|&&x| x).count() < base.1.iter().filter(|&&x| x).count());
        }
        check::<3, 9>();
        check::<5, 25>();
        check::<7, 49>();
        check::<9, 81>();
        check::<11, 121>();
        assert_eq!([3usize, 5, 7, 9, 11].map(|k| default_trim(k * k)), [2, 6, 12, 20, 30]);
    }

    #[test]
    fn empty_and_cancel() {
        let psi = Array2::<f64>::zeros((2, 9));
        assert_eq!(revise_all::<3, 9, StdSort>(psi.view(), None).0.dim(), (0, 7));
        let psi = Array2::<f64>::zeros((10, 10));
        let stop = AtomicBool::new(true);
        assert!(revise_all_cancellable::<3, 9, StdSort>(psi.view(), None, &stop).is_err());
        assert!(revise_par_cancellable::<3, 9, StdSort>(psi.view(), None, &stop).is_err());
    }

    /// The limits documented in the module: on steep fringes a large window is never revised,
    /// and a centre exactly pi away from a uniform neighbourhood is not detected.
    #[test]
    fn centre_relative_unwrap_limits() {
        let mut seed = 18u64;
        let psi = image(40, 37, |x, y| 0.5 * x - 0.2 * y + 0.02 * x * y + 1.5 * lcg(&mut seed));
        let frac = |m: Array2<bool>| m.iter().filter(|&&x| x).count() as f64 / m.len() as f64;
        assert!(frac(revise_all::<3, 9, StdSort>(psi.view(), None).1) > 0.15);
        assert_eq!(frac(revise_all::<7, 49, StdSort>(psi.view(), None).1), 0.0);
        assert_eq!(frac(revise_all::<9, 81, StdSort>(psi.view(), None).1), 0.0);
        // neighbours all near +-pi (physically one phase), half folding to each side of the centre
        let mut opposite = Array2::from_shape_fn((3, 3), |(y, x)| if (y * 3 + x) % 2 == 0 { PI - 0.01 } else { -PI + 0.01 });
        opposite[(1, 1)] = 0.0;
        assert_eq!(revise_at::<3, 9, StdSort, _>(&opposite, 1, 1, 2), (0.0, false));
    }
}
