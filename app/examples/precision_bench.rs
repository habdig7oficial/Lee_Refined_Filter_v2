//! Cost and accuracy of each GPU precision ([`GpuPrecision`]) on this machine's GPU, against
//! the $f\_{64}$ CPU filter, for `precision.md`:
//!
//! ```sh
//! cargo run --release -p app --example precision_bench -- [sizes ...] > docs/precision/native_metal.json
//! WGPU_BACKEND=vulkan cargo run --release -p app --example precision_bench   # another backend
//! ```
//!
//! For each square size (default 512, 2048, 4096) of a noisy-fringe image (vieira 9×9, adaptive
//! width, the library defaults): the best of `REPS` (default 5) end-to-end times of the CPU rayon
//! filter and of the GPU in every precision, phase only and all outputs, and the agreement of each
//! GPU result with the CPU (median / p99 / max $\vert\Delta\hat\psi\vert$, share off by more than
//! $10^{-3}$ rad). The image is passed as `Complex<f64>` to both, so that the CPU's reference
//! phases are not rounded to $f\_{32}$. Also the noise-table build time per grid size. Prints JSON
//! on stdout and a table on stderr.
use lib::gpu::{Gpu, GpuPrecision, Outputs, lee2020_filter_gpu_planes};
use lib::model::vieira::ADAPTIVE9;
use lib::noise::{Lee, NoiseConfig, NoiseTable};
use num_complex::Complex;
use std::fmt::Write;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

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

fn best(reps: usize, mut f: impl FnMut()) -> f64 {
    (0..reps)
        .map(|_| {
            let t = Instant::now();
            f();
            t.elapsed().as_secs_f64() * 1e3
        })
        .fold(f64::INFINITY, f64::min)
}

fn main() {
    let mut sizes: Vec<usize> = std::env::args().skip(1).map(|s| s.parse().expect("sizes are integers")).collect();
    if sizes.is_empty() {
        sizes = vec![512, 2048, 4096];
    }
    let reps: usize = std::env::var("REPS").ok().and_then(|s| s.parse().ok()).unwrap_or(5);
    let gpu = Gpu::new().expect("no GPU");
    let check = gpu.df64_check();
    eprintln!("adapter {} ({}), df64 self-test: {check:?}", gpu.adapter(), gpu.backend());
    let mut js = String::new();
    let _ = write!(js, "{{\n  \"adapter\": \"{}\",\n  \"backend\": \"{}\",\n  \"df64_check\": \"{check:?}\",\n  \"reps\": {reps},\n", gpu.adapter(), gpu.backend());

    // table build times
    js.push_str("  \"table_build_ms\": [\n");
    let mut rows = Vec::new();
    for l in [1.0, 4.0, 16.0] {
        for n in [256usize, 1024, 4096] {
            let ms = best(3, || drop(std::hint::black_box({ #[allow(deprecated)] NoiseTable::build_with(&Lee::new(l), 0.9, false, n) })));
            eprintln!("table L = {l:>4}, n = {n:>5}: {ms:7.1} ms");
            rows.push(format!("    {{\"looks\": {l}, \"n\": {n}, \"ms\": {ms:.3}}}"));
        }
    }
    let _ = write!(js, "{}\n  ],\n  \"runs\": [\n", rows.join(",\n"));

    let w = &ADAPTIVE9;
    let opts = lib::FilterOptions::default();
    let stop = AtomicBool::new(false);
    let precs = [GpuPrecision::F32, GpuPrecision::Df64Sums, GpuPrecision::Df64Full];
    let mut runs = Vec::new();
    eprintln!("{:>5} {:<10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}", "size", "precision", "phase ms", "all ms", "median", "p99", "max", ">1e-3");
    for &n in &sizes {
        let z = image(n);
        // the table is built once, outside the timing (as the GPU runs below)
        let table = NoiseConfig::new(4.0).build();
        let reference = lib::lee2020_filter_par(w, &z, None, n, n, &table, &opts);
        let cpu_ms = best(reps.min(3), || drop(std::hint::black_box(lib::lee2020_filter_par(w, &z, None, n, n, &table, &opts))));
        eprintln!("{n:>5} {:<10} {cpu_ms:>10.1} {:>10} (rayon, f64)", "cpu", "");
        runs.push(format!("    {{\"size\": {n}, \"precision\": \"cpu-f64\", \"phase_ms\": {cpu_ms:.3}, \"all_ms\": {cpu_ms:.3}}}"));
        for &p in &precs {
            if p.is_df64() && !matches!(check, lib::gpu::Df64Check::Ok { .. }) {
                continue;
            }
            gpu.set_precision(p).unwrap();
            // the table of the requested precision (256 intervals for f32, else 1024)
            let noise = NoiseConfig::new(4.0).build_for(p == GpuPrecision::F32);
            let run = |o: Outputs| lee2020_filter_gpu_planes(w, &z, None, n, n, &noise, &opts, &gpu, o, &stop).unwrap();
            let res = run(Outputs::PhaseOnly); // warm-up: pipelines, buffers
            let phase_ms = best(reps, || drop(std::hint::black_box(run(Outputs::PhaseOnly))));
            let all_ms = best(reps, || drop(std::hint::black_box(run(Outputs::All))));
            let ph = res.phase_f64();
            let mut d: Vec<f64> = ph
                .iter()
                .zip(reference.iter())
                .map(|(a, b)| {
                    let x = a - b.phase;
                    (x - std::f64::consts::TAU * (x / std::f64::consts::TAU).round()).abs()
                })
                .collect();
            let off = d.iter().filter(|&&x| x > 1e-3).count();
            d.sort_by(f64::total_cmp);
            let q = |f: f64| d[((d.len() - 1) as f64 * f) as usize];
            eprintln!("{n:>5} {:<10} {phase_ms:>10.1} {all_ms:>10.1} {:>10.2e} {:>10.2e} {:>10.2e} {:>10}", p.name(), q(0.5), q(0.99), q(1.0), off);
            runs.push(format!(
                "    {{\"size\": {n}, \"precision\": \"{}\", \"phase_ms\": {phase_ms:.3}, \"all_ms\": {all_ms:.3}, \"median\": {:e}, \"p99\": {:e}, \"max\": {:e}, \"off_1e3\": {off}, \"centres\": {}}}",
                p.name(),
                q(0.5),
                q(0.99),
                q(1.0),
                d.len()
            ));
        }
    }
    let _ = write!(js, "{}\n  ]\n}}\n", runs.join(",\n"));
    print!("{js}");
}
