//! Data-parallel (rayon) versions of [`crate::interferogram::gen_phase`] and [`crate::e_pow_phase`].
//!
//! Both maps are purely element-wise, so every pixel $(k\_x, k\_y)$ is independent:
//!
//! $$\psi(k\_x, k\_y) = \operatorname{atan2}\big(\Im z(k\_x, k\_y),\ \Re z(k\_x, k\_y)\big) \in (-\pi, \pi]$$
//!
//! $$e^{j\psi(k\_x, k\_y)} = \cos\psi(k\_x, k\_y) + j \sin\psi(k\_x, k\_y)$$
//!
//! $\mathcal{O}(1)$ work per pixel, split into chunks of rows over the rayon pool. The same
//! scalar functions as the sequential versions run on every pixel, so the results are
//! bit-identical to them.
//!
//! (Until 2026-12-21 this module held the Burn backend; it was removed because it was the
//! slowest one everywhere, see `optimizations.md`, "Removed: Burn backend".)

use ndarray::{Array2, ArrayBase, Data, Ix2};
use num_complex::Complex;
use num_traits::float::Float;
use rayon::prelude::*;

/// Pixels per rayon task: large enough that the task overhead is negligible.
const CHUNK: usize = 1 << 14;

/// Parallel [`crate::interferogram::gen_phase`]: $\psi = \arg z$ for every pixel.
///
/// `arr` is the row-major image $z$ of shape $(\text{rows}, \text{cols})$.
///
/// # Panics
///
/// If $\vert arr \vert \neq \text{rows} \cdot \text{cols}$ (same contract as the sequential version).
pub fn gen_phase<T: Float + Send + Sync>(arr: &[Complex<T>], rows: usize, cols: usize) -> Array2<T> {
    assert_eq!(arr.len(), rows * cols, "Array dimensions do not match input lenght");
    let mut psi = vec![T::zero(); arr.len()];
    psi.par_chunks_mut(CHUNK).zip(arr.par_chunks(CHUNK)).for_each(|(o, z)| {
        for (o, z) in o.iter_mut().zip(z) {
            *o = z.arg();
        }
    });
    Array2::from_shape_vec((rows, cols), psi).unwrap()
}

/// Parallel [`crate::e_pow_phase`]: $e^{j\psi} = \cos\psi + j\sin\psi$ for every pixel.
pub fn e_pow_phase<T, S>(arr: &ArrayBase<S, Ix2>) -> Array2<Complex<T>>
where
    T: Float + Send + Sync,
    S: Data<Elem = T> + Sync,
{
    let (rows, cols) = arr.dim();
    let mut out = vec![Complex::new(T::zero(), T::zero()); rows * cols];
    // one task per row (any memory layout of `arr`), written in row-major order
    out.par_chunks_mut(cols.max(1)).enumerate().for_each(|(r, o)| {
        for (o, &x) in o.iter_mut().zip(arr.row(r)) {
            *o = Complex::new(x.cos(), x.sin());
        }
    });
    Array2::from_shape_vec((rows, cols), out).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::Complex64;

    #[test]
    fn bit_identical_to_sequential() {
        let (r, c) = (37, 1201);
        let z: Vec<Complex64> = (0..r * c).map(|i| Complex64::from_polar(1.0 + (i % 7) as f64, 0.013 * i as f64)).collect();
        let psi = gen_phase(&z, r, c);
        assert_eq!(psi, crate::interferogram::gen_phase(&z, r, c));
        assert_eq!(e_pow_phase(&psi), crate::e_pow_phase(&psi));
        let t = psi.t();
        assert_eq!(e_pow_phase(&t), crate::e_pow_phase(&t));
        assert_eq!(gen_phase::<f64>(&[], 0, 5).dim(), (0, 5));
    }
}
