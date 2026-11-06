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

/// Calculates the area of a circle given its radius.
///
/// Mathematical formula:
/// $A = \pi r^2$
///
/// Or as a display block equation:
/// $$ \int_{-\infty}^{\infty} e^{-x^2} dx = \sqrt{\pi} $$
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_works() {
        let result = add(2, 2);
        assert_eq!(result, 4);
    }
}
