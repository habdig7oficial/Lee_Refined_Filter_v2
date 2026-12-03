//! Generates the InSAR image of a specific channel

use num_complex::Complex;
use num_traits::float::Float;

/// Generates the image Phase of a specific channel (see HH HV VV)
///
/// For now use it just to visualization 
/// $\gamma \(kx,ky\)$ or $\psi$
pub fn gen_phase<T: Float>(arr: &[Complex<T>], cols: usize) -> Vec<Vec<T>> {
    arr
        .chunks(cols)
        .map(|row|
            row.iter().map(|x| x.arg()).collect()
        ).collect()
}

#[cfg(feature = "flatten-array")]
pub fn gen_phase_arr<T: Float + Zero>(arr: &[Complex<T>], cols: usize) {
    let phase: [[T; ROWS]; COLS] = [[T::zeros(); rows]; cols]; 

}
