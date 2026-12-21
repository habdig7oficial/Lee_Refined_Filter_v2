//! Where the time of the rayon CPU filter goes, stage by stage (vieira 9×9 adaptive, default
//! options, local coherence): `cargo run --release -p app --example cpu_profile [n]` (default 2048).
//! Each stage is the call `lee2020_filter_cancellable(…, parallel = true, …)` makes; best of 5.
use lib::model::lee::revise::revise_sized;
use lib::model::mmse::{CentreValue, MmseInput, MmseVariant, mmse_par_cancellable};
use lib::model::vieira::ADAPTIVE9;
use lib::model::{coarse, refine, select};
use lib::noise::NoiseConfig;
use lib::{DEFAULT_BLOCK, phasor};
use ndarray::Array2;
use num_complex::{Complex, Complex64};
use rayon::prelude::*;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

fn best<R>(name: &str, total: &mut f64, mut f: impl FnMut() -> R) -> R {
    let mut t = f64::INFINITY;
    let mut out = None;
    for _ in 0..5 {
        let s = Instant::now();
        let r = std::hint::black_box(f());
        t = t.min(s.elapsed().as_secs_f64());
        out = Some(r);
    }
    *total += t;
    eprintln!("{name:34} {:7.1} ms", 1e3 * t);
    out.unwrap()
}

fn main() {
    let n: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(2048);
    let mut seed = 1u64;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let z: Vec<Complex<f32>> = (0..n * n)
        .map(|k| {
            let (x, y) = ((k % n) as f64, (k / n) as f64);
            let z = Complex::from_polar(0.5 + rnd(), 0.8 * x - 0.3 * y + rnd() - 0.5);
            Complex::new(z.re as f32, z.im as f32)
        })
        .collect();
    let noise = NoiseConfig::new(4.0).build();
    let stop = AtomicBool::new(false);
    let w = &ADAPTIVE9;
    let mut total = 0.0;

    let psi = best("phase psi = arg z", &mut total, || {
        Array2::from_shape_vec((n, n), z.par_iter().map(|v| v.arg() as f64).collect::<Vec<f64>>()).unwrap()
    });
    let u = best("phasors e^{j psi}", &mut total, || {
        Array2::from_shape_vec((n, n), z.par_iter().map(phasor).collect::<Vec<Complex64>>()).unwrap()
    });
    let rev = best("revision 3x3", &mut total, || revise_sized(psi.view(), 3, None, true, &stop).unwrap().0);
    let co = best("coarse step (atoms)", &mut total, || coarse::narrow_down_par_cancellable(w, &u, DEFAULT_BLOCK, &stop).unwrap());
    let re = best("IDW refinement", &mut total, || refine::refine_par_cancellable(w, &co, &stop).unwrap());
    let sel = best("selection (strip vs Omega)", &mut total, || select::select_par_cancellable(w, &u, &co, &re, &stop).unwrap());
    best("  of which: fringe-rate map", &mut 0.0, || lib::model::fringe::fringe_map(&u.view(), 4, true, &stop).unwrap());
    best("  of which: noise stats per centre", &mut 0.0, || sel.iter().map(|s| { let st = noise.stats(s.magnitude); st.0 + st.1 }).sum::<f64>());
    best("MMSE (incl. fringe rate, width)", &mut total, || {
        let inp = MmseInput { psi: psi.view(), phasors: u.view(), reference: rev.view(), coherence: None };
        mmse_par_cancellable(w, inp, &sel, &noise, CentreValue::Revised, MmseVariant::Complex, &stop).unwrap()
    });
    eprintln!("{:34} {:7.1} ms", "sum", 1e3 * total);
}
