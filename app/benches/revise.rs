//! Step 3, revised centre estimate: which sorting algorithm is fastest, for few (9) and more
//! (121) elements (`cargo bench -p app --bench revise`).
//!
//! * `trimmed N`: the work per window, i.e. sort (or select) + ranks $t+1$, $n-t$ + the trimmed sum,
//!   on 1024 windows of unwrapped-phase-like values ($t = \lfloor n/4 \rfloor$).
//! * `revise KxK 1024²`: the whole revision of a noisy-fringe image, single thread, per sorter;
//!   plus rayon for the default sorter.

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use lib::model::lee::revise::*;
use ndarray::Array2;
use std::hint::black_box;

fn lcg(seed: &mut u64) -> f64 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

/// 1024 windows: a centre value plus noise, as after the unwrap.
fn windows<const N: usize>() -> Vec<[f64; N]> {
    let mut s = N as u64;
    (0..1024).map(|_| { let c = 3.0 * lcg(&mut s); core::array::from_fn(|_| c + 1.2 * lcg(&mut s)) }).collect()
}

fn trimmed_group<const N: usize>(c: &mut Criterion) {
    let ws = windows::<N>();
    let t = default_trim(N);
    let mut g = c.benchmark_group(format!("trimmed n={N}"));
    g.throughput(Throughput::Elements(ws.len() as u64));
    macro_rules! one {
        ($s:ty) => {
            g.bench_function(<$s as Sorter>::NAME, |b| b.iter(|| {
                let mut acc = 0.0;
                for w in &ws {
                    let mut v = *w;
                    acc += <$s>::trimmed(&mut v, t).sum;
                }
                black_box(acc)
            }));
        };
    }
    one!(StdSort);
    one!(StdUnstable);
    one!(Insertion);
    one!(Network);
    one!(Select);
    g.finish();
}

fn image() -> Array2<f64> {
    let mut s = 7u64;
    Array2::from_shape_fn((1024, 1024), |(y, x)| wrap(0.05 * x as f64 - 0.03 * y as f64 + 1.2 * lcg(&mut s)))
}

fn revise_group<const K: usize, const N: usize>(c: &mut Criterion, psi: &Array2<f64>) {
    let mut g = c.benchmark_group(format!("revise {K}x{K} 1024²"));
    g.sample_size(10);
    g.throughput(Throughput::Elements(psi.len() as u64));
    macro_rules! one {
        ($s:ty) => {
            g.bench_function(BenchmarkId::new("single", <$s as Sorter>::NAME), |b| b.iter(|| black_box(revise_all::<K, N, $s>(psi.view(), None))));
        };
    }
    one!(StdSort);
    one!(StdUnstable);
    one!(Insertion);
    one!(Network);
    one!(Select);
    g.bench_function(BenchmarkId::new("rayon", "network"), |b| b.iter(|| black_box(revise_par::<K, N, Network>(psi.view(), None))));
    g.bench_function(BenchmarkId::new("rayon", "std"), |b| b.iter(|| black_box(revise_par::<K, N, StdSort>(psi.view(), None))));
    g.finish();
}

fn bench_trimmed(c: &mut Criterion) {
    trimmed_group::<9>(c);
    trimmed_group::<25>(c);
    trimmed_group::<49>(c);
    trimmed_group::<81>(c);
    trimmed_group::<121>(c);
}

fn bench_revise(c: &mut Criterion) {
    let psi = image();
    revise_group::<3, 9>(c, &psi);
    revise_group::<5, 25>(c, &psi);
    revise_group::<7, 49>(c, &psi);
    revise_group::<9, 81>(c, &psi);
    revise_group::<11, 121>(c, &psi);
}

criterion_group!(benches, bench_trimmed, bench_revise);
criterion_main!(benches);
