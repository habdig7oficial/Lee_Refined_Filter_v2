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


/// Calc mean for all directional windows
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

pub const CCK : [[f64; model::DIM];  model::DIM] = cck_matrix::<{model::DIM}>();

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_works() {
        let result = add(2, 2);
        assert_eq!(result, 4);
    }
}
