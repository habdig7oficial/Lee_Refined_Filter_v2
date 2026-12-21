//! Adaptive Gauss–Kronrod (7, 15) quadrature, the scheme of QUADPACK's `qag` (and R's
//! `integrate`) without the extrapolation.
//!
//! On a panel $[a, b]$ the 15-point Kronrod rule $K\_{15}$ (exact for polynomials of degree 22)
//! and the embedded 7-point Gauss rule $G\_7$ (degree 13) share 7 nodes; $\vert K\_{15} - G\_7\vert$
//! estimates the panel error. The panel with the largest error is bisected until
//!
//! $$\sum \vert K\_{15} - G\_7 \vert \le \max(\varepsilon\_{abs},\ \varepsilon\_{rel} \vert I \vert)$$
//!
//! or the panel limit is reached. The interval starts split into 16 panels: Kronrod nodes do
//! not include the endpoints, and a narrow peak on a panel boundary (the pdfs peak at
//! $\psi = 0$, an endpoint of $\int\_0^{\psi}$) would otherwise be invisible to the first panel.
//! The phase pdfs are smooth (analytic) but sharply peaked for
//! large $L$ and $\vert\rho\vert \to 1$, which the adaptivity handles.

/// Kronrod nodes $x\_i$ (positive half, centre last).
const XGK: [f64; 8] = [
    0.991455371120812639206854697526329,
    0.949107912342758524526189684047851,
    0.864864423359769072789712788640926,
    0.741531185599394439863864773280788,
    0.586087235467691130294144845693013,
    0.405845151377397166906606412076961,
    0.207784955007898467600689403773245,
    0.0,
];
/// Kronrod weights.
const WGK: [f64; 8] = [
    0.022935322010529224963732008058970,
    0.063092092629978553290700663189204,
    0.104790010322250183839876322541518,
    0.140653259715525918745189590510238,
    0.169004726639267902826583426598550,
    0.190350578064785409913256402421014,
    0.204432940075298892414161999234649,
    0.209482141084727828012999174891714,
];
/// Gauss weights at the odd Kronrod nodes `XGK[1], XGK[3], XGK[5], XGK[7]`.
const WG: [f64; 4] = [
    0.129484966168869693270611432679082,
    0.279705391489276667901467771423780,
    0.381830050505118944950369775488975,
    0.417959183673469387755102040816327,
];

/// $(K\_{15}, \vert K\_{15} - G\_7\vert)$ on $[a, b]$.
fn gk15(f: &impl Fn(f64) -> f64, a: f64, b: f64) -> (f64, f64) {
    let (c, h) = (0.5 * (a + b), 0.5 * (b - a));
    let fc = f(c);
    let (mut k, mut g) = (WGK[7] * fc, WG[3] * fc);
    for i in 0..7 {
        let d = h * XGK[i];
        let s = f(c - d) + f(c + d);
        k += WGK[i] * s;
        if i % 2 == 1 {
            g += WG[i / 2] * s;
        }
    }
    (k * h, ((k - g) * h).abs())
}

/// $\int\_a^b f$ to $\max(\varepsilon\_{abs}, \varepsilon\_{rel}\vert I\vert)$, with at most 1000 panels.
/// Returns the integral and the error estimate.
pub fn integrate(f: impl Fn(f64) -> f64, a: f64, b: f64, eps_abs: f64, eps_rel: f64) -> (f64, f64) {
    if a == b {
        return (0.0, 0.0);
    }
    const START: usize = 16;
    let mut panels: Vec<(f64, f64, f64, f64)> = (0..START)
        .map(|i| {
            let (pa, pb) = (a + (b - a) * i as f64 / START as f64, a + (b - a) * (i + 1) as f64 / START as f64);
            let (r, e) = gk15(&f, pa, pb);
            (pa, pb, r, e)
        })
        .collect();
    let (mut total, mut err) = (panels.iter().map(|p| p.2).sum::<f64>(), panels.iter().map(|p| p.3).sum::<f64>());
    while err > eps_abs.max(eps_rel * total.abs()) && panels.len() < 1000 {
        let (i, _) = panels.iter().enumerate().fold((0, -1.0), |m, (i, p)| if p.3 > m.1 { (i, p.3) } else { m });
        let (pa, pb, pr, pe) = panels.swap_remove(i);
        let mid = 0.5 * (pa + pb);
        let (r1, e1) = gk15(&f, pa, mid);
        let (r2, e2) = gk15(&f, mid, pb);
        total += r1 + r2 - pr;
        err += e1 + e2 - pe;
        panels.push((pa, mid, r1, e1));
        panels.push((mid, pb, r2, e2));
    }
    // re-sum to avoid the drift of the running updates
    let total = panels.iter().map(|p| p.2).sum();
    let err = panels.iter().map(|p| p.3).sum();
    (total, err)
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::f64::consts::PI;

    #[test]
    fn exact_for_degree_22_on_one_panel() {
        // \int_{-1}^{1} x^{2n} = 2/(2n+1)
        for n in 0..=11 {
            let (r, _) = gk15(&|x: f64| x.powi(2 * n), -1.0, 1.0);
            assert!((r - 2.0 / (2 * n + 1) as f64).abs() < 1e-14, "degree {}", 2 * n);
        }
    }

    #[test]
    fn known_integrals() {
        let (r, _) = integrate(|x: f64| x.sin(), 0.0, PI, 1e-14, 1e-13);
        assert!((r - 2.0).abs() < 1e-13);
        // narrow Gaussian: \int e^{-x^2/(2 s^2)} = s sqrt(2 pi)
        let s = 1e-3;
        let (r, _) = integrate(|x: f64| (-(x * x) / (2.0 * s * s)).exp(), -PI, PI, 1e-16, 1e-12);
        // peak on the boundary, as the pdfs on [0, psi]
        let (h, _) = integrate(|x: f64| (-(x * x) / (2.0 * s * s)).exp(), 0.0, PI, 1e-16, 1e-12);
        assert!((h - 0.5 * s * (2.0 * PI).sqrt()).abs() < 1e-14, "{h}");
        assert!((r - s * (2.0 * PI).sqrt()).abs() < 1e-14, "{r}");
        assert_eq!(integrate(|x: f64| x, 1.0, 1.0, 1e-12, 1e-12).0, 0.0);
    }
}
