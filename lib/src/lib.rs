#![allow(incomplete_features)]
#![feature(generic_const_exprs)] // needs rust nightly features

use num_complex::Complex;
use num_traits::float::*;
use ndarray::{ArrayView2, Array2, ArrayBase, Ix2, Data};

pub mod interferogram;
pub mod model;
mod util;

// Implements ${e^\psi z}$
///
/// Calculates $e^{\psi z}$, necessary for $e^{j \gamma \(kx, ky\)}$
pub fn e_pow_phase<T: Float, S>(arr: &ArrayBase<S, Ix2>) -> Array2<Complex<T>> where S: Data<Elem = T> {
    arr.mapv(|x| Complex::new(x.cos(), x.sin()))
}


pub fn sar_filter<T: Float>(arr: &[Complex<T>], rows: usize, cols: usize) {
    let phase = crate::interferogram::gen_phase(arr, rows, cols);
    let e_pow_ph = e_pow_phase(&phase);

    //let r = WINDOW11X11.pre.narrow_down(&e_pow_ph, );
}
