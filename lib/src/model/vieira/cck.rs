//! Distance weights $C\_{ck}$ of [(Lee et al., 2020)](https://ieeexplore.ieee.org/document/8906002),
//! stored as a radial table.
//!
//! $$C\_{ck} = \frac{1}{\sqrt{(c\_x - k\_x)^2 + (c\_y - k\_y)^2}}$$
//!
//! $C\_{ck}$ depends only on $r^2 = \Delta x^2 + \Delta y^2$ (it is invariant under the whole
//! $D\_4$ group and more), so instead of the $N \times N$ matrix the table
//! $T[r^2] = 1/\sqrt{r^2}$, $r^2 \in [0, 2e^2]$, $e = \lfloor N/2 \rfloor$, is stored and read as
//! $T[\Delta x^2 + \Delta y^2]$: no centre offset, no $\vert \cdot \vert$, no branches.
//! For $N = 11$ that is $2 \cdot 25 + 1 = 51$ entries instead of $121$;
//! $T\_{0} = +\infty$ (centre pixel), as in the original matrix.
//!
//! Further described in: Enhanced Interferometric Phase Noise Filtering of the Refined InSAR Filter.

/// Length of the radial table: $2e^2 + 1$, $e = \lfloor N/2 \rfloor$.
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

/// IDW weight table of the refinement (eq. 10): [`cck_table`] with the centre entry set to
/// zero,
///
/// $$T\_{idw}(0) = 0, \qquad T\_{idw}(r^2) = \frac{1}{\sqrt{r^2}} \quad (r^2 > 0).$$
///
/// eq. 10 is undefined at the centre ($c\_{cc} = 1/0$), and the centre is the pixel being
/// estimated, so it must not vote. Zeroing $T(0)$ removes it from
/// $\sum\_k c\_{ck} d\_{ck} e^{j2\gamma\_k}$ without a test on the centre position in the hot loop.
pub const fn idw_table<const R: usize>() -> [f64; R] {
    let mut t = cck_table::<R>();
    t[0] = 0.0;
    t
}

#[cfg(test)]
mod tests {
    use crate::mask_list;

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
                // IDW table: identical except the centre, which does not vote
                assert_eq!(m.idw(dx, dy), if dx == 0 && dy == 0 { 0.0 } else { want });
            }
        }
    }
}
