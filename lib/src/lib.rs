#![feature(generic_const_exprs)]

use num_complex::Complex;
use num_traits::float::*;
use ndarray::ArrayView2;

pub mod interferogram;
pub mod model;

// Implements ${e^\psi z}$
///
/// Calculates $e^{\psi z}$, necessary for $e^{j \gamma \(kx, ky\)}$
pub fn e_pow_phase<T: Clone + Float>(arr: &[T], cols: usize) -> Vec<Vec<Complex<T>>> {
    arr
        .chunks(cols)
        .map(|row|
            row.iter().map(|&x| Complex::new(x.cos(), x.sin())).collect()
        ).collect()
}


/// Calculates mean for all directional windows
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
}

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




pub fn sar_filter<T: Float>(arr: &[Complex<T>], cols: usize) {
    let phase = crate::interferogram::gen_phase(arr, cols);
    //let e_pow_phase = e_pow_phase(&phase, cols);
}
