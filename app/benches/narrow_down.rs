//! `narrow_down` over a whole image, three ways (`cargo bench -p app`):
//!
//! * `single_thread`: [`PreMask::narrow_down_all`], one core, $f_{64}$.
//! * `cpu`: [`PreMask::narrow_down_par`], rayon tiles of [`lib::DEFAULT_BLOCK`], $f_{64}$.
//! * `gpu`: [`lib::parallel::narrow_down_burn`] on wgpu (Metal / Vulkan / DX12), $f_{32}$,
//!   **including** upload and readback, i.e. end to end as a caller sees it.
//!
//! Throughput is reported in interior centres $(R - 2e)(C - 2e)$ per second.

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use lib::model::vieira::{PreMask, WINDOW11X11};
use lib::parallel::{Device, narrow_down_burn};
use ndarray::Array2;
use num_complex::Complex64;
use std::hint::black_box;

/// $e^{j\psi}$ of a noisy fringe pattern, $\psi = 0.8x - 0.3y + \text{noise}$.
fn phasor(size: usize) -> Array2<Complex64> {
    let mut seed = 1u64;
    Array2::from_shape_fn((size, size), |(y, x)| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let noise = (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
        Complex64::from_polar(1.0, 0.8 * x as f64 - 0.3 * y as f64 + noise)
    })
}

fn bench(c: &mut Criterion) {
    let pre = &WINDOW11X11.pre;
    let gpu = Device::wgpu(Default::default());
    let mut g = c.benchmark_group("narrow_down 11x11");
    g.sample_size(10);

    for size in [256usize, 1024, 2048] {
        let z = phasor(size);
        let (r, cl) = PreMask::<11, { lib::model::vieira::PRE_POINTS_11X11 }>::interior(size, size);
        g.throughput(Throughput::Elements((r * cl) as u64));

        g.bench_with_input(BenchmarkId::new("single_thread", size), &z, |b, z| {
            b.iter(|| black_box(pre.narrow_down_all(z)))
        });
        g.bench_with_input(BenchmarkId::new("cpu", size), &z, |b, z| {
            b.iter(|| black_box(pre.narrow_down_par(z, lib::DEFAULT_BLOCK)))
        });
        narrow_down_burn(pre, &z, &gpu); // compile kernels / warm the device once
        g.bench_with_input(BenchmarkId::new("gpu", size), &z, |b, z| {
            b.iter(|| black_box(narrow_down_burn(pre, z, &gpu)))
        });
    }
    g.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
