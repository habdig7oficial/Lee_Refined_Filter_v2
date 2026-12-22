//! Run-time cost of the noise-table size $n$ on each path, for `precision.md`:
//!
//! ```sh
//! cargo run --release -p app --example table_cost -- [sizes ...]   # default 512 2048
//! ```
//!
//! * the one-off build ([`NoiseConfig::build`]) per $n$, $L = 4$;
//! * one lookup ([`NoiseStats::stats`]) on the CPU, averaged over $10^6$ random $\vert\rho\vert$;
//! * the whole filter (vieira 9×9 adaptive, phase only for the GPU) on the rayon CPU and on the
//!   GPU in `f32` and `df64`, with tables of $n \in \\{256, 1024, 4096\\}$ built **outside** the
//!   timing. The sizes are interleaved within each repetition, so that a drift of the machine's
//!   load does not favour one of them; best of `REPS` (default 7).
use lib::gpu::{Gpu, GpuPrecision, Outputs, lee2020_filter_gpu_planes_with_precision};
use lib::model::vieira::ADAPTIVE9;
use lib::noise::NoiseConfig;
use num_complex::Complex;
use std::hint::black_box;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

const NS: [usize; 3] = [256, 1024, 4096];

fn image(n: usize) -> Vec<Complex<f64>> {
    let mut seed = 1u64;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..n * n)
        .map(|k| {
            let (x, y) = ((k % n) as f64, (k / n) as f64);
            Complex::from_polar(0.5 + rnd(), 0.8 * x - 0.3 * y + 1.5 * (rnd() - 0.5))
        })
        .collect()
}

fn ms(f: impl FnOnce()) -> f64 {
    let t = Instant::now();
    f();
    t.elapsed().as_secs_f64() * 1e3
}

fn main() {
    let mut sizes: Vec<usize> = std::env::args().skip(1).map(|s| s.parse().expect("sizes are integers")).collect();
    if sizes.is_empty() {
        sizes = vec![512, 2048];
    }
    let reps: usize = std::env::var("REPS").ok().and_then(|s| s.parse().ok()).unwrap_or(7);
    let cfg = NoiseConfig::new(4.0);
    let tables: Vec<_> = NS.iter().map(|&n| cfg.table_size(n).build()).collect();

    println!("build and lookup (L = 4):");
    let rho: Vec<f64> = (0..1_000_000u64).map(|k| (k.wrapping_mul(2654435761) % 1_000_003) as f64 / 1_000_003.0).collect();
    for (i, &n) in NS.iter().enumerate() {
        let build = (0..3).map(|_| ms(|| drop(black_box(cfg.table_size(n).build())))).fold(f64::INFINITY, f64::min);
        let look = (0..5)
            .map(|_| {
                ms(|| {
                    let mut s = 0.0;
                    for &r in &rho {
                        let (a, b) = tables[i].stats(black_box(r));
                        s += a + b;
                    }
                    black_box(s);
                })
            })
            .fold(f64::INFINITY, f64::min);
        println!("  n = {n:>4}: build {build:6.1} ms, lookup {:5.1} ns", look * 1e6 / rho.len() as f64);
    }

    let gpu = Gpu::new().expect("no GPU");
    let df64 = gpu.df64_supported();
    println!("filter, best of {reps} ({} / {}):", gpu.adapter(), gpu.backend());
    let opts = lib::FilterOptions::default();
    let stop = AtomicBool::new(false);
    let w = &ADAPTIVE9;
    for &size in &sizes {
        let z = image(size);
        let mut paths: Vec<(&str, Option<GpuPrecision>)> = vec![("cpu (rayon, f64)", None), ("gpu f32", Some(GpuPrecision::F32))];
        if df64 {
            paths.push(("gpu df64", Some(GpuPrecision::Df64Full)));
        }
        for (name, p) in paths {
            let run = |t: &lib::noise::NoiseStats| match p {
                None => drop(black_box(lib::lee2020_filter_par(w, &z, None, size, size, t, &opts))),
                Some(p) => drop(black_box(lee2020_filter_gpu_planes_with_precision(w, &z, None, size, size, t, &opts, &gpu, Outputs::PhaseOnly, Some(p), &stop).unwrap())),
            };
            for t in &tables {
                run(t); // warm-up (pipelines, buffers, rayon)
            }
            let mut best = [f64::INFINITY; NS.len()];
            for _ in 0..reps {
                for (i, t) in tables.iter().enumerate() {
                    best[i] = best[i].min(ms(|| run(t)));
                }
            }
            let rel = |i: usize| 100.0 * (best[i] / best[0] - 1.0);
            println!(
                "  {size:>4}² {name:<17} n=256 {:7.2} ms   n=1024 {:7.2} ms ({:+.1} %)   n=4096 {:7.2} ms ({:+.1} %)",
                best[0], best[1], rel(1), best[2], rel(2)
            );
        }
    }
}
