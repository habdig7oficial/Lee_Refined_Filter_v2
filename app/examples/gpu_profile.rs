//! Where the time of the GPU full filter goes (2048², vieira 9×9 adaptive, local coherence):
//! `cargo run --release -p app --example gpu_profile --features lib/progress`.
//! The per-phase lines come from `lib`'s `progress` feature; this prints the end-to-end time.
//! `PRECISION=f32|df64-sums|df64` selects the GPU arithmetic (default: the library's, df64).
use lib::gpu::{Gpu, Outputs, lee2020_filter_gpu, lee2020_filter_gpu_planes};
use std::sync::atomic::AtomicBool;
use lib::model::vieira::{ADAPTIVE9, DEFAULT_INDEX, FIXED9};
use lib::noise::NoiseConfig;
use num_complex::Complex;
use std::time::Instant;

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
    let gpu = Gpu::new().expect("no GPU");
    if let Ok(p) = std::env::var("PRECISION") {
        gpu.set_precision(lib::gpu::GpuPrecision::parse(&p).expect("PRECISION: f32, df64-sums or df64")).unwrap();
    }
    let noise = NoiseConfig::new(4.0).build();
    // REVISE=0: no centre revision (the mmse pass without its rank counting)
    let opts = if std::env::var("REVISE").as_deref() == Ok("0") { lib::FilterOptions { revise: None, ..Default::default() } } else { Default::default() };
    let stop = AtomicBool::new(false);
    // WIN=fixed: the fixed w = 3 strips (no fringe-rate estimate in the mmse pass)
    let w = if std::env::var("WIN").as_deref() == Ok("fixed") { &FIXED9[DEFAULT_INDEX] } else { &ADAPTIVE9 };
    for (name, mode) in [("records (Array2<Filtered>)", None), ("planes, all", Some(Outputs::All)), ("planes, phase only", Some(Outputs::PhaseOnly))] {
        let mut best = f64::INFINITY;
        for _ in 0..6 {
            let t = Instant::now();
            match mode {
                None => drop(std::hint::black_box(lee2020_filter_gpu(w, &z, None, n, n, &noise, &opts, &gpu))),
                Some(o) => drop(std::hint::black_box(lee2020_filter_gpu_planes(w, &z, None, n, n, &noise, &opts, &gpu, o, &stop).unwrap())),
            }
            best = best.min(t.elapsed().as_secs_f64());
        }
        eprintln!("{name:28}: best of 6 {:.1} ms (end to end, incl. dropping the result)", 1e3 * best);
    }
}
