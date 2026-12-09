#![feature(generic_const_exprs)]

use num_complex::Complex;
use num_traits::float::*;
use ndarray::{ArrayView2, Array2, ArrayBase, Ix2, Data};

pub mod interferogram;
pub mod model;
pub mod util;

// Implements ${e^\psi z}$
///
/// Calculates $e^{\psi z}$, necessary for $e^{j \gamma \(kx, ky\)}$
pub fn e_pow_phase<T: Float, S>(arr: &ArrayBase<S, Ix2>) -> Array2<Complex<T>> where S: Data<Elem = T> {
    arr.mapv(|x| Complex::new(x.cos(), x.sin()))
}


/// Calculates mean for all directional windows
/*
pub fn e_mean_phase<T: Clone + Float, const N : usize>(arr: &[Complex<T>], cols: usize, rows: usize) -> Vec<Vec<Complex<T>>> {
    let arr_view = ArrayView2::from_shape((rows, cols), arr).unwrap();


    let res: Vec<Vec<Complex<T>>> = arr_view
        .windows((N, N))
        .into_iter()
        .map(|window| window[[N / 2, N / 2]].clone() * window[[N / 2, N / 2]].clone())
        .collect::<Vec<_>>()
        .chunks(cols - N + 1)
        .map(|row| row.to_vec())
        .collect();
    res
}*/

const fn sqrt(val : f64) -> f64 {
    if val == 0.0 {
        return 0.0;
    }
    let mut x : f64 = val;
    let mut i = 0;

    while i < 10 {
        x = 0.5 * (x + val / x);
        i += 1;
    }
    return x;
}




pub fn sar_filter<T: Float>(arr: &[Complex<T>], rows: usize, cols: usize) {
    let phase = crate::interferogram::gen_phase(arr, rows, cols);
    let e_pow_ph = e_pow_phase(&phase);
}
