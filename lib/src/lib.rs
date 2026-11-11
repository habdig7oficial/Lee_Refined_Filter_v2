use num_complex::Complex;
use num_traits::float::*;
use ndarray::ArrayView2;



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


pub fn e_mean_phase<T: Clone + Float + std::fmt::Display, const N : usize>(arr: &[T], cols: usize, rows: usize) -> Vec<Vec<T>> {
    let arr_view = ArrayView2::from_shape((rows, cols), arr).unwrap();

    let mut myvec = Vec::new();

    for i in 0..cols {
        myvec.push(Vec::new());
    }

    for window in arr_view.windows((N, N)) {
        println!("{}", window)
    }

    myvec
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

/// Implements the $C_{ck}$ equation of [Lee 2020](https://ieeexplore.ieee.org/document/8906002)
///
/// Further described in: Enhanced Interferometric Phase Noise Filtering of the Refined InSAR Filter
///
/// $C_{ck} = 1 / \sqrt{(cx - kx)^2 + (cy - ky)^2}$
pub const fn cck_matrix<const SIZE : usize>() -> [[f64; SIZE]; SIZE] {
    let mut matrix : [[f64; SIZE]; SIZE] = [[0.0; SIZE]; SIZE];
    let center : isize = (SIZE / 2) as isize;

    let mut i = 0;
    while i < SIZE {
        let mut j = 0;
        while j < SIZE {
            let x = (center - i as isize) as f64;
            let y = (center - j as isize) as f64;
            matrix[i][j] = 1.0 / sqrt(x * x + y * y);
            j += 1;
        }
        i += 1;
    }

    return matrix;
}

/// Size of the $N \times N$ Sliding window. In Lee 2020 the default size is $11 \times 11$
pub const DIM : usize = 11;
pub const CCK : [[f64; DIM]; DIM] = cck_matrix::<DIM>();

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_works() {
        let result = add(2, 2);
        assert_eq!(result, 4);
    }
}
