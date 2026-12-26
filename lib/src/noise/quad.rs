//! Adaptive Gauss–Kronrod (7, 15) quadrature, the scheme of QUADPACK's `qag` (and R's
//! `integrate`) without the extrapolation.
//!
//! On a panel $[a, b]$ the 15-point Kronrod rule $K\_{15}$ (exact for polynomials of degree 22)
//! and the embedded 7-point Gauss rule $G\_7$ (degree 13) share 7 nodes; $\vert K\_{15} - G\_7\vert$
//! estimates the panel error. The panel with the largest error is bisected until
//!
//! $$\sum \vert K\_{15} - G\_7 \vert \le \max(\varepsilon\_{abs},\ \varepsilon\_{rel} \vert I \vert)$$
//!
//! or the panel limit is reached. The panel error is QUADPACK's (`qk15`) rescaled estimate rather
//! than the raw difference, which overstates the error of $K\_{15}$ by orders of magnitude for
//! smooth integrands:
//!
//! $$e = I\_{asc}\min\Big(1, \big(200\,\vert K\_{15} - G\_7\vert / I\_{asc}\big)^{3/2}\Big), \qquad
//!   e \ge 50\,\varepsilon\_{64}\,I\_{abs},$$
//!
//! with $I\_{abs} = \int\vert f\vert$ and $I\_{asc} = \int\vert f - \bar f\vert$ on the panel (both by $K\_{15}$).
//! The floor at the rounding level stops the bisection there: with the raw difference, a
//! tolerance near $\varepsilon\_{64}$ was never met, the panel limit was reached (100× the time)
//! and the rounding of 1000 panel sums made the result *less* accurate. Panel sums are added with
//! Neumaier's compensated summation.
//!
//! The interval starts split into 16 panels: Kronrod nodes do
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

/// $(K\_{15}, e)$ on $[a, b]$, with QUADPACK's error estimate $e$ (see the [module docs](self)).
fn gk15(f: &impl Fn(f64) -> f64, a: f64, b: f64) -> (f64, f64) {
    let (c, h) = (0.5 * (a + b), 0.5 * (b - a));
    let fc = f(c);
    let mut fv = [(0.0, 0.0); 7];
    let (mut k, mut g, mut kabs) = (WGK[7] * fc, WG[3] * fc, WGK[7] * fc.abs());
    for i in 0..7 {
        let d = h * XGK[i];
        let (f1, f2) = (f(c - d), f(c + d));
        fv[i] = (f1, f2);
        k += WGK[i] * (f1 + f2);
        kabs += WGK[i] * (f1.abs() + f2.abs());
        if i % 2 == 1 {
            g += WG[i / 2] * (f1 + f2);
        }
    }
    let mean = 0.5 * k;
    let mut asc = WGK[7] * (fc - mean).abs();
    for i in 0..7 {
        asc += WGK[i] * ((fv[i].0 - mean).abs() + (fv[i].1 - mean).abs());
    }
    let (res, resabs, resasc) = (k * h, kabs * h.abs(), asc * h.abs());
    let mut err = ((k - g) * h).abs();
    if resasc != 0.0 && err != 0.0 {
        err = resasc * (200.0 * err / resasc).powf(1.5).min(1.0);
    }
    if resabs > f64::MIN_POSITIVE / (50.0 * f64::EPSILON) {
        err = err.max(50.0 * f64::EPSILON * resabs);
    }
    (res, err)
}

/// Neumaier's compensated sum.
/// [`sum`] of a slice (Neumaier's compensated sum).
pub(crate) fn neumaier(v: &[f64]) -> f64 {
    sum(v.iter().copied())
}

fn sum(v: impl Iterator<Item = f64>) -> f64 {
    let (mut s, mut c) = (0.0f64, 0.0f64);
    for x in v {
        let t = s + x;
        c += if s.abs() >= x.abs() { (s - t) + x } else { (x - t) + s };
        s = t;
    }
    s + c
}

/// $\int\_a^b f$ by the fixed composite rule: $K\_{15}$ on `panels` equal panels, compensated sum.
/// An independent check of [`integrate`] (no adaptivity, no error estimate).
pub fn integrate_uniform(f: impl Fn(f64) -> f64, a: f64, b: f64, panels: usize) -> f64 {
    sum((0..panels).map(|i| {
        let (pa, pb) = (a + (b - a) * i as f64 / panels as f64, a + (b - a) * (i + 1) as f64 / panels as f64);
        gk15(&f, pa, pb).0
    }))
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
    // re-sum (compensated) to avoid the drift of the running updates
    let total = sum(panels.iter().map(|p| p.2));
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
