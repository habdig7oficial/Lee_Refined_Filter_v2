//! Browser tests (`wasm-pack test --headless --chrome`): the bindings against the library, and
//! WebGPU against the CPU.
#![cfg(target_arch = "wasm32")]

use lee_filter::{FilterOptions, init_gpu, lee2020_filter};
use lib::model::vieira::{ADAPTIVE9, FIXED9};
use lib::model::windows::WindowSet;
use num_complex::Complex;
use wasm_bindgen_test::*;

wasm_bindgen_test_configure!(run_in_browser);

/// Noisy fringes $z = A e^{j\psi}$, deterministic, interleaved $(\Re z, \Im z)$.
fn image(rows: usize, cols: usize) -> Vec<f32> {
    let mut s = 7u64;
    let mut rnd = move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..rows * cols)
        .flat_map(|k| {
            let (x, y) = ((k % cols) as f64, (k / cols) as f64);
            let z = Complex::from_polar(0.5 + rnd(), 0.05 * x * x / cols as f64 - 0.3 * y + 1.2 * (rnd() - 0.5));
            [z.re as f32, z.im as f32]
        })
        .collect()
}

/// Output shape of window set `w` on an $R \times C$ image.
fn interior<W: WindowSet>(_: &W, rows: usize, cols: usize) -> (usize, usize) {
    W::interior(rows, cols)
}

fn opts(device: &str, width: Option<f64>) -> FilterOptions {
    let mut o = FilterOptions::new();
    o.device = device.into();
    o.looks = 4.0;
    o.width = width;
    o
}

/// The CPU path of the binding equals calling the library directly, bit for bit (adaptive and a
/// fixed width), and argument errors are reported.
#[wasm_bindgen_test]
async fn cpu_equals_the_library() {
    let (rows, cols) = (48, 57);
    let z = image(rows, cols);
    let zc: Vec<Complex<f32>> = z.chunks_exact(2).map(|p| Complex::new(p[0], p[1])).collect();
    let noise = lib::noise::NoiseConfig::new(4.0).build();
    let o = lib::FilterOptions::default();
    for (width, direct) in [
        (None, lib::lee2020_filter(&ADAPTIVE9, &zc, None, rows, cols, &noise, &o)),
        (Some(2.0), lib::lee2020_filter(&FIXED9[2], &zc, None, rows, cols, &noise, &o)),
    ] {
        let r = lee2020_filter(z.clone(), rows, cols, Some(opts("cpu", width))).await.unwrap();
        assert_eq!((r.rows(), r.cols()), interior(&ADAPTIVE9, rows, cols));
        assert_eq!(r.device(), "cpu");
        let phase = r.phase().to_vec();
        let want: Vec<f32> = direct.iter().map(|f| f.phase as f32).collect();
        assert_eq!(phase, want);
    }
    assert!(lee2020_filter(z.clone(), rows, cols + 1, None).await.is_err());
    assert!(lee2020_filter(z.clone(), rows, cols, Some(opts("tpu", None))).await.is_err());
    assert!(lee2020_filter(z, rows, cols, Some(opts("cpu", Some(2.7)))).await.is_err());
}

/// WebGPU agrees with the CPU as on native GPUs: phase within $10^{-3}$ rad except at
/// near-ties (sigma-range boundary, window selection), at most 0.5 % of the centres. Skipped
/// when the browser has no WebGPU.
#[wasm_bindgen_test]
async fn gpu_matches_cpu() {
    if !init_gpu().await {
        web_sys_log("no WebGPU in this browser: gpu_matches_cpu skipped");
        return;
    }
    web_sys_log(&format!("gpu_matches_cpu on WebGPU adapter {:?}", lee_filter::gpu_adapter()));
    let (rows, cols) = (64, 80);
    let z = image(rows, cols);
    let g = lee2020_filter(z.clone(), rows, cols, Some(opts("gpu", None))).await.unwrap();
    let c = lee2020_filter(z, rows, cols, Some(opts("cpu", None))).await.unwrap();
    assert_eq!(g.device(), "gpu");
    let (pg, pc) = (g.phase().to_vec(), c.phase().to_vec());
    let off = pg
        .iter()
        .zip(&pc)
        .filter(|(a, b)| {
            let d = (*a - *b).rem_euclid(std::f32::consts::TAU);
            d.min(std::f32::consts::TAU - d) > 1e-3
        })
        .count();
    web_sys_log(&format!("gpu_matches_cpu: {off} of {} centres differ by more than 1e-3 rad", pg.len()));
    assert!(off * 200 <= pg.len(), "{off} of {} centres differ", pg.len());
}

#[wasm_bindgen::prelude::wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = console, js_name = log)]
    fn web_sys_log(s: &str);
}
