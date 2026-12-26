//! Run-time cost of the noise tables on each path, for `precision.md`:
//!
//! ```sh
//! cargo run --release -p app --example table_cost -- [sizes ...]   # default 512 2048
//! ```
//!
//! * the one-off cost, $L = 4$: building a Chebyshev table ([`NoiseTable::build`]), reading the
//!   embedded one ([`precomputed::lee`]), and building the deprecated PCHIP tables of
//!   $n \in \\{256, 1024, 4096\\}$;
//! * one lookup ([`NoiseStats::stats`](lib::noise::NoiseStats::stats)) on the CPU, averaged over
//!   $10^6$ random $\vert\rho\vert$;
//! * the whole filter (vieira 9×9 adaptive, phase only for the GPU) on the rayon CPU and on the
//!   GPU in `f32` and `df64`, with the Chebyshev table and the PCHIP tables of $n = 256$ and 1024
//!   built **outside** the timing. The tables are interleaved within each repetition, so that a
//!   drift of the machine's load does not favour one of them; best of `REPS` (default 7).
use lib::gpu::{Gpu, GpuPrecision, Outputs, lee2020_filter_gpu_planes_with_precision};
use lib::model::vieira::ADAPTIVE9;
use lib::noise::{precomputed, Interpolation, Lee, NoiseConfig, NoiseStats, NoiseTable};
use num_complex::Complex;
use std::hint::black_box;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

const NS: [usize; 3] = [256, 1024, 4096];

fn best(n: usize, mut f: impl FnMut()) -> f64 {
    (0..n).map(|_| ms(&mut f)).fold(f64::INFINITY, f64::min)
}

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
    let pchip = cfg.interpolation(Interpolation::Pchip);
    // (name, statistics): the Chebyshev default (the embedded table for L = 4) and PCHIP 256 / 1024
    let tables: Vec<(String, NoiseStats)> = std::iter::once(("chebyshev".to_string(), cfg.build()))
        .chain(NS[..2].iter().map(|&n| (format!("pchip {n}"), pchip.table_size(n).build())))
        .collect();

    println!("one-off cost (L = 4):");
    println!("  chebyshev: build {:6.2} ms, read embedded {:6.4} ms", best(5, || drop(black_box(NoiseTable::build(&Lee::new(4.0), 0.9, false)))), best(50, || drop(black_box(precomputed::lee(4.0, 0.9, false)))));
    for &n in &NS {
        println!("  pchip {n:>4}: build {:6.1} ms", best(3, || drop(black_box(pchip.table_size(n).build()))));
    }
    println!("lookup (L = 4, 10^6 random |rho|):");
    let rho: Vec<f64> = (0..1_000_000u64).map(|k| (k.wrapping_mul(2654435761) % 1_000_003) as f64 / 1_000_003.0).collect();
    let direct = cfg.lookup(false).build();
    for (name, t) in &tables {
        let look = best(5, || {
            let mut s = 0.0;
            for &r in &rho {
                let (a, b) = t.stats(black_box(r));
                s += a + b;
            }
            black_box(s);
        });
        // largest difference from the direct solve on 2000 of the points
        let err = rho.iter().step_by(500).map(|&r| {
            let ((a, b), (p, q)) = (t.stats(r), direct.stats(r));
            ((a - p) / p).abs().max(((b - q) / q).abs())
        }).fold(0.0f64, f64::max);
        println!("  {name:<10}: {:5.1} ns per lookup, max relative error {err:.1e}", look * 1e6 / rho.len() as f64);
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
            for (_, t) in &tables {
                run(t); // warm-up (pipelines, buffers, rayon)
            }
            let mut b = vec![f64::INFINITY; tables.len()];
            for _ in 0..reps {
                for (i, (_, t)) in tables.iter().enumerate() {
                    b[i] = b[i].min(ms(|| run(t)));
                }
            }
            let mut line = format!("  {size:>4}² {name:<17}");
            for (i, (tn, _)) in tables.iter().enumerate() {
                line += &format!("  {tn} {:7.2} ms ({:+.1} %)", b[i], 100.0 * (b[i] / b[0] - 1.0));
            }
            println!("{line}");
        }
    }
}
