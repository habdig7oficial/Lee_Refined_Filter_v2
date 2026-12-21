//! Phase-noise models, Lee (1994, ${}_2F_1$) vs Gierull (2021, closed form) (`cargo bench -p app --bench noise`):
//!
//! * `pdf`: 1000 evaluations over $\psi \in [-\pi, \pi]$ per $(\vert\rho\vert, L)$, both models;
//! * `table build`: [`NoiseTable::build`] ($n = 256$, parallel), both models;
//! * `per pixel`: what the filter pays per pixel for $(\psi_\xi, \sigma_v^2)$, a table lookup vs. the
//!   R reference's approach (root search + integrals for every pixel).

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use lib::noise::{Gierull, Lee, NoiseTable, PhaseModel, table};
use std::hint::black_box;

fn psis() -> Vec<f64> {
    (0..1000).map(|i| -std::f64::consts::PI + 2.0 * std::f64::consts::PI * i as f64 / 999.0).collect()
}

fn bench_pdf(c: &mut Criterion) {
    let mut g = c.benchmark_group("pdf (1000 points)");
    let xs = psis();
    g.throughput(Throughput::Elements(xs.len() as u64));
    for (rho, l) in [(0.7, 4u32), (0.7, 16), (0.95, 16), (0.99, 64), (0.7, 170)] {
        let id = format!("rho={rho} L={l}");
        let (lee, gierull) = (Lee::new(l as f64), Gierull::new(l));
        g.bench_with_input(BenchmarkId::new("lee", &id), &xs, |b, xs| b.iter(|| xs.iter().map(|&x| lee.pdf(x, rho)).sum::<f64>()));
        g.bench_with_input(BenchmarkId::new("gierull", &id), &xs, |b, xs| b.iter(|| xs.iter().map(|&x| gierull.pdf(x, rho)).sum::<f64>()));
    }
    g.finish();
}

fn bench_tables(c: &mut Criterion) {
    let mut g = c.benchmark_group("table build");
    g.sample_size(10);
    for l in [4u32, 16, 64] {
        g.bench_function(BenchmarkId::new("lee", l), |b| b.iter(|| black_box(NoiseTable::build(&Lee::new(l as f64), 0.9, false))));
        g.bench_function(BenchmarkId::new("gierull", l), |b| b.iter(|| black_box(NoiseTable::build(&Gierull::new(l), 0.9, false))));
    }
    g.finish();
}

fn bench_per_pixel(c: &mut Criterion) {
    let mut g = c.benchmark_group("per pixel (psi_xi, sigma_v2)");
    let rhos: Vec<f64> = (0..1000).map(|i| 0.05 + 0.9 * ((i * 7919) % 1000) as f64 / 1000.0).collect();
    g.throughput(Throughput::Elements(rhos.len() as u64));
    let m = Gierull::new(16);
    let t = NoiseTable::build(&m, 0.9, false);
    g.bench_function("table lookup", |b| b.iter(|| rhos.iter().map(|&r| t.psi_xi(r) + t.sigma_v2(r)).sum::<f64>()));
    g.sample_size(10);
    g.bench_function("direct (root + integrals, as the R reference)", |b| {
        b.iter(|| rhos.iter().map(|&r| {
            let p = table::psi_xi(&m, r, 0.9);
            p + table::sigma_v2(&m, r, p, 0.9, false)
        }).sum::<f64>())
    });
    g.finish();
}

criterion_group!(benches, bench_pdf, bench_tables, bench_per_pixel);
criterion_main!(benches);
