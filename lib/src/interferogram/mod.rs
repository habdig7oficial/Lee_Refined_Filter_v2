//! Generates the InSAR image of a specific channel

use num_complex::Complex;
use num_traits::float::Float;
use ndarray::Array2;

/// Generates the image Phase of a specific channel (see HH HV VV)
///
/// For now use it just to visualization 
/// $\gamma(k\_x, k\_y)$ or $\psi$
pub fn gen_phase<T: Float>(arr: &[Complex<T>], rows: usize, cols: usize) -> Array2<T> {
    let flat_phases: Vec<T> = arr.iter().map(|x| x.arg()).collect();

    Array2::from_shape_vec((rows, cols), flat_phases)
        .expect("Array dimensions do not match input lenght")
}
