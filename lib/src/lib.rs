use num_complex::Complex;

pub fn gen_phase<T: Clone + num_traits::float::Float>(arr: &[Complex<T>], cols: usize) -> Vec<Vec<T>> {
    arr
        .chunks(cols)
        .map(|row|
            row.iter().map(|x| x.im.clone().atan2(x.re) ).collect()
        ).collect()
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

/// Implements the (1) equation of Lee 2020
///
/// Further described in: Enhanced Interferometric Phase Noise Filtering of the Refined InSAR Filter
///
/// $W_{ck} = 1 / \sqrt{(cx - kx)^2 + (cy - ky)^2}$
pub const fn wck_matrix<const SIZE : usize>() -> [[f64; SIZE]; SIZE] {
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

pub const DIM : usize = 11;
pub const WCK : [[f64; DIM]; DIM] = wck_matrix::<DIM>();

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_works() {
        let result = add(2, 2);
        assert_eq!(result, 4);
    }
}
