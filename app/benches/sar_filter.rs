//! End-to-end [`lib::sar_filter`] (premask direction + IDW refinement + directional / $\Omega$
//! selection) on every backend, for vieira's windows and the paper's (`LEE2020`), plus the IDW
//! refinement alone (`cargo bench -p app`):
//!
//! * `single_thread`: [`lib::sar_filter`], one core, $f_{64}$;
//! * `cpu`: [`lib::sar_filter_par`], rayon tiles of [`lib::DEFAULT_BLOCK`], $f_{64}$;
//! * `burn`: [`lib::sar_filter_burn`], Burn `conv2d`s on wgpu, $f_{32}$;
//! * `gpu`: [`lib::gpu::sar_filter_gpu`], native WGSL kernel on wgpu, $f_{32}$.
//!
//! The input is the raw interferogram $z$ as `Complex<f32>` (what NumPy's `complex64` gives),
//! so every timing **includes** computing $e^{j\psi}$, and for the GPU backends the upload and
//! the readback: end to end as a caller sees it. Each GPU path is warmed up once first
//! (shader compilation, device allocation).
//!
//! Throughput is reported in interior centres $(R - 2e)(C - 2e)$ per second.

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use lib::gpu::{Gpu, sar_filter_gpu};
use lib::model::lee::LEE2020;
use lib::model::vieira::WINDOW11X11;
use lib::model::windows::WindowSet;
use lib::parallel::Device;
use num_complex::Complex;
use std::hint::black_box;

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
            let z = Complex::from_polar(0.5 + rnd(), 0.8 * x - 0.3 * y + rnd() - 0.5);
            Complex::new(z.re as f32, z.im as f32)
        })
        .collect()
}

fn bench(c: &mut Criterion) {
    bench_model(c, "sar_filter 11x11", &*WINDOW11X11);
    bench_model(c, "sar_filter lee2020", &LEE2020);
}

/// The 4 backends on one window set (vieira's `WINDOW11X11`, or the paper's `LEE2020`, each with
/// its default IDW).
fn bench_model<W: WindowSet>(c: &mut Criterion, name: &str, w: &W) {
    let burn = Device::wgpu(Default::default());
    let gpu = Gpu::new().expect("no GPU adapter");
    let mut g = c.benchmark_group(name);
    g.sample_size(10);

    for size in [256usize, 1024, 2048] {
        let z = image(size);
        let (r, cl) = W::interior(size, size);
        g.throughput(Throughput::Elements((r * cl) as u64));

        g.bench_with_input(BenchmarkId::new("single_thread", size), &z, |b, z| {
            b.iter(|| black_box(lib::sar_filter(w, z, size, size)))
        });
        g.bench_with_input(BenchmarkId::new("cpu", size), &z, |b, z| {
            b.iter(|| black_box(lib::sar_filter_par(w, z, size, size, lib::DEFAULT_BLOCK)))
        });
        lib::sar_filter_burn(w, &z, size, size, &burn); // warm up
        g.bench_with_input(BenchmarkId::new("burn", size), &z, |b, z| {
            b.iter(|| black_box(lib::sar_filter_burn(w, z, size, size, &burn)))
        });
        sar_filter_gpu(w, &z, size, size, &gpu); // warm up
        g.bench_with_input(BenchmarkId::new("gpu", size), &z, |b, z| {
            b.iter(|| black_box(sar_filter_gpu(w, z, size, size, &gpu)))
        });
    }
    g.finish();
}

/// The IDW refinement alone (CPU), on the coarse map of the same images: isolates its cost
/// from the rest of the pipeline.
fn bench_refine(c: &mut Criterion) {
    let w = &*WINDOW11X11;
    let mut g = c.benchmark_group("refine 11x11");
    g.sample_size(10);
    for size in [256usize, 1024, 2048] {
        let z = image(size);
        let u = ndarray::Array2::from_shape_vec((size, size), z.iter().map(|v| {
            let p = v.arg() as f64;
            num_complex::Complex64::new(p.cos(), p.sin())
        }).collect()).unwrap();
        let coarse = w.pre.narrow_down_par(&u, lib::DEFAULT_BLOCK);
        g.throughput(Throughput::Elements(coarse.len() as u64));
        g.bench_with_input(BenchmarkId::new("single_thread", size), &coarse, |b, cm| b.iter(|| black_box(w.refine_all(cm))));
        g.bench_with_input(BenchmarkId::new("cpu", size), &coarse, |b, cm| b.iter(|| black_box(w.refine_par(cm))));
    }
    g.finish();
}

criterion_group!(benches, bench, bench_refine);
criterion_main!(benches);
