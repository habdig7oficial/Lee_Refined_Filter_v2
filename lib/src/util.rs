
use core::f64::consts::{PI, TAU};

// ---------------------------------------------------------------------------
// const sin / cos (f64::sin / f64::cos are not const)
// ---------------------------------------------------------------------------

/// Wrap angle into [-π, π).
const fn wrap(theta: f64) -> f64 {
    let t = theta / TAU + 0.5;
    let mut k = t as i64;
    if (k as f64) > t {
        k -= 1; // floor for negatives
    }
    theta - (k as f64) * TAU
}

pub const fn sin(theta: f64) -> f64 {
    let x = wrap(theta);
    let x2 = x * x;
    let (mut term, mut sum, mut n) = (x, x, 1.0);
    let mut i = 0;
    while i < 20 {
        term *= -x2 / ((n + 1.0) * (n + 2.0));
        sum += term;
        n += 2.0;
        i += 1;
    }
    sum
}

pub const fn cos(theta: f64) -> f64 {
    sin(theta + PI / 2.0)
}

pub const fn sqrt(val : f64) -> f64 {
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

