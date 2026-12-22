//! Cost of each GPU precision ([`GpuPrecision`]) against the $f\_{64}$ CPU filter
//! (`cargo bench -p app --bench precision`; `WGPU_BACKEND=vulkan|dx12|metal` picks the backend):
//!
//! * `{backend}/cpu/{size}`: [`lib::lee2020_filter_par`] (rayon), the $f\_{64}$ reference;
//! * `{backend}/{precision}/{size}`: [`lee2020_filter_gpu_planes_with_precision`], phase only, for
//!   `f32`, `df64-sums` and `df64`.
//!
//! The input is a noisy fringe pattern as `Complex<f32>`, vieira 9×9 with adaptive width (the
//! library defaults), $L = 4$. The noise table is the one each path uses by default: $n = 1024$
//! intervals, $n = 256$ for the $f\_{32}$ GPU. Times are end to end (upload, every pass, readback);
//! the per-pass split is `examples/gpu_profile.rs` (`PRECISION=f32|df64-sums|df64`), the
//! accuracy of each mode `examples/precision_bench.rs`.
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use lib::gpu::{Gpu, GpuPrecision, Outputs, lee2020_filter_gpu_planes_with_precision};
use lib::model::vieira::ADAPTIVE9;
use lib::model::windows::WindowSet;
use lib::noise::NoiseConfig;
use num_complex::Complex;
use std::hint::black_box;
use std::sync::atomic::AtomicBool;

/// A noisy fringe pattern $z = A e^{j\psi}$, $\psi = 0.8x - 0.3y + \text{noise}$, random $A$.
fn image(size: usize) -> Vec<Complex<f32>> {
    let mut seed = 1u64;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..size * size)
        .map(|k| {
            let (x, y) = ((k % size) as f64, (k / size) as f64);
            let z = Complex::from_polar(0.5 + rnd(), 0.8 * x - 0.3 * y + 1.5 * (rnd() - 0.5));
            Complex::new(z.re as f32, z.im as f32)
        })
        .collect()
}

/// Output shape of a square image of side `size` for window set `W`.
fn interior<W: WindowSet>(_: &W, size: usize) -> (usize, usize) {
    W::interior(size, size)
}

fn bench(c: &mut Criterion) {
    let gpu = Gpu::new().expect("no GPU adapter");
    let backend = gpu.backend();
    let opts = lib::FilterOptions::default();
    let cfg = NoiseConfig::new(4.0);
    let (full, small) = (cfg.build(), cfg.build_for(true));
    let df64 = gpu.df64_supported();
    let mut g = c.benchmark_group(format!("precision {backend}"));
    g.sample_size(10);
    for size in [512usize, 2048] {
        let z = image(size);
        let (r, cl) = interior(&ADAPTIVE9, size);
        g.throughput(Throughput::Elements((r * cl) as u64));
        g.bench_with_input(BenchmarkId::new("cpu", size), &z, |b, z| {
            b.iter(|| black_box(lib::lee2020_filter_par(&ADAPTIVE9, z, None, size, size, &full, &opts)))
        });
        for p in [GpuPrecision::F32, GpuPrecision::Df64Sums, GpuPrecision::Df64Full] {
            if p.is_df64() && !df64 {
                eprintln!("{backend}: df64 fails its self-test, {} skipped", p.name());
                continue;
            }
            let noise = if p == GpuPrecision::F32 { &small } else { &full };
            let run = || lee2020_filter_gpu_planes_with_precision(&ADAPTIVE9, &z, None, size, size, noise, &opts, &gpu, Outputs::PhaseOnly, Some(p), &AtomicBool::new(false)).unwrap();
            run(); // warm-up: shader compilation
            g.bench_function(BenchmarkId::new(p.name(), size), |b| b.iter(|| black_box(run())));
        }
    }
    g.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
