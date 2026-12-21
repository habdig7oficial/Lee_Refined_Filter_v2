//! Symmetric padding, kept **outside** the filter.
//!
//! The filter only visits centres whose whole $N \times N$ window lies inside the image, so its
//! output is $(R - 2e) \times (C - 2e)$, $e = \lfloor N/2 \rfloor$. To get one result per input
//! pixel, pad the image by $e$ on every side first. The `*_same` functions
//! ([`sar_filter_same`](crate::sar_filter_same) and siblings) do exactly that.
//!
//! The padding mirrors the image **including** the edge sample, like NumPy's
//! `numpy.pad(z, p, mode="symmetric")`: index $i$ of a padded axis of length $n$ reads
//!
//! $$\mathrm{src}(i) = \begin{cases} k & k \lt  n \\\\ 2n - 1 - k & k \ge n \end{cases},
//!   \qquad k = i \bmod 2n,$$
//!
//! so $-1 \mapsto 0$, $-2 \mapsto 1$, $n \mapsto n - 1$, and pads wider than the image keep
//! reflecting periodically, as NumPy does.

/// Source index of padded index `i` on an axis of length `n > 0` (see the [module docs](self)).
#[inline]
pub fn symmetric_index(i: isize, n: usize) -> usize {
    let k = i.rem_euclid(2 * n as isize) as usize;
    if k < n { k } else { 2 * n - 1 - k }
}

/// Pads a row-major `rows × cols` image by `p` on every side, mirroring the edge sample
/// (`numpy.pad(..., mode="symmetric")`). Returns the padded image and its shape
/// $(R + 2p,\ C + 2p)$. An empty image stays empty.
pub fn pad_symmetric<T: Copy>(arr: &[T], rows: usize, cols: usize, p: usize) -> (Vec<T>, usize, usize) {
    assert_eq!(arr.len(), rows * cols, "Array dimensions do not match input lenght");
    if rows == 0 || cols == 0 {
        return (Vec::new(), rows, cols);
    }
    let (pr, pc) = (rows + 2 * p, cols + 2 * p);
    let cols_src: Vec<usize> = (0..pc).map(|x| symmetric_index(x as isize - p as isize, cols)).collect();
    let mut out = Vec::with_capacity(pr * pc);
    for y in 0..pr {
        let row = &arr[symmetric_index(y as isize - p as isize, rows) * cols..][..cols];
        out.extend(cols_src.iter().map(|&x| row[x]));
    }
    (out, pr, pc)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Matches `numpy.pad(np.arange(3), 4, mode="symmetric")` = `[2 2 1 0 0 1 2 2 1 0 0]` (checked with NumPy).
    #[test]
    fn numpy_symmetric_1d() {
        let got: Vec<usize> = (-4..7).map(|i| symmetric_index(i, 3)).collect();
        assert_eq!(got, [2, 2, 1, 0, 0, 1, 2, 2, 1, 0, 0]);
    }

    #[test]
    fn pad_2d() {
        // [[1, 2, 3], [4, 5, 6]] padded by 1
        let (v, r, c) = pad_symmetric(&[1, 2, 3, 4, 5, 6], 2, 3, 1);
        assert_eq!((r, c), (4, 5));
        assert_eq!(v, [1, 1, 2, 3, 3, 1, 1, 2, 3, 3, 4, 4, 5, 6, 6, 4, 4, 5, 6, 6]);
        assert_eq!(pad_symmetric::<u8>(&[], 0, 4, 3).0.len(), 0);
        // the interior is the original
        let (v, _, c) = pad_symmetric(&(0..20).collect::<Vec<_>>(), 4, 5, 5);
        for y in 0..4 {
            assert_eq!(&v[(y + 5) * c + 5..][..5], &(y * 5..y * 5 + 5).collect::<Vec<_>>()[..]);
        }
    }
}
