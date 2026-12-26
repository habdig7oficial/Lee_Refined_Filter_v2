//! GPU benchmark of the full filter (vieira 9×9, adaptive width, library defaults) on a real
//! interferogram exported by `scripts/real_data_bench.py prep`:
//!
//! ```sh
//! cargo run --release -p app --example real_data -- target/real_data/swiss_alps [crop ...]
//! ```
//!
//! For the whole image and for centred square crops (default 2048 and 4096), it prints:
//! - **cold**: the first call on a new device (adapter, pipelines and buffers created);
//! - **warm**: the best of 5 calls, for phase-only and full output, with the coherence raster
//!   and with the local estimate $h\_{\hat q}$.
//!
//! It also times the rayon CPU filter once on the largest crop. Times run from the host's
//! complex64 slice to the planes in host memory; reading the file is not included.
//! `WIN=fixed` uses the fixed $w = 3$ strips instead of the adaptive width; `CPU=0` skips the
//! CPU timing. A crop larger than the image (e.g. 99999) times the whole image only. Results:
//! `optimizations.md` §27.
use lib::gpu::{Gpu, Outputs, lee2020_filter_gpu_planes};
use lib::model::vieira::{ADAPTIVE9, DEFAULT_INDEX, FIXED9};
use lib::model::windows::WindowSet;
use lib::noise::NoiseConfig;
use num_complex::Complex;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

fn field(json: &str, key: &str) -> String {
    let at = json.find(&format!("\"{key}\"")).unwrap_or_else(|| panic!("{key} missing in the header"));
    let rest = &json[at + key.len() + 2..];
    let rest = rest[rest.find(':').unwrap() + 1..].trim_start();
    rest[..rest.find([',', '\n', '}']).unwrap()].trim().to_string()
}

fn read<T: Copy>(path: &str, n: usize, from: fn([u8; 4]) -> f32, per: usize) -> Vec<f32> {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    assert_eq!(b.len(), 4 * per * n, "{path}: unexpected size");
    b.chunks_exact(4).map(|c| from(c.try_into().unwrap())).collect()
}

fn crop<T: Copy>(a: &[T], cols: usize, r0: usize, c0: usize, h: usize, w: usize) -> Vec<T> {
    (r0..r0 + h).flat_map(|r| a[r * cols + c0..r * cols + c0 + w].iter().copied()).collect()
}

fn main() {
    let mut args = std::env::args().skip(1);
    let prefix = args.next().expect("usage: real_data <prefix> [crop ...]");
    let mut crops: Vec<usize> = args.map(|s| s.parse().expect("crop sizes are integers")).collect();
    if crops.is_empty() {
        crops = vec![2048, 4096];
    }
    let meta = std::fs::read_to_string(format!("{prefix}.json")).expect("header");
    let (rows, cols): (usize, usize) = (field(&meta, "rows").parse().unwrap(), field(&meta, "cols").parse().unwrap());
    let looks: f64 = field(&meta, "looks").parse().unwrap();
    let t = Instant::now();
    let zf = read::<f32>(&format!("{prefix}.c64"), rows * cols, f32::from_le_bytes, 2);
    let z: Vec<Complex<f32>> = zf.chunks_exact(2).map(|p| Complex::new(p[0], p[1])).collect();
    drop(zf);
    let coh: Option<Vec<f64>> = (field(&meta, "coherence") == "true")
        .then(|| read::<f32>(&format!("{prefix}.coh.f32"), rows * cols, f32::from_le_bytes, 1).into_iter().map(f64::from).collect());
    eprintln!("{prefix}: {rows} x {cols} ({:.1} Mpx), L = {looks}, coherence raster: {}, read in {:.1} s",
        (rows * cols) as f64 / 1e6, coh.is_some(), t.elapsed().as_secs_f64());

    let t = Instant::now();
    let noise = NoiseConfig::new(looks).build();
    eprintln!("noise statistics for L = {looks}: {:.3} ms", 1e3 * t.elapsed().as_secs_f64());
    // WIN=fixed: the fixed w = 3 strips instead of the adaptive width
    if std::env::var("WIN").as_deref() == Ok("fixed") {
        run(&FIXED9[DEFAULT_INDEX], &z, coh.as_deref(), rows, cols, &noise, &crops);
    } else {
        run(&ADAPTIVE9, &z, coh.as_deref(), rows, cols, &noise, &crops);
    }
}

fn run<W: WindowSet>(w: &W, z: &[Complex<f32>], coh: Option<&[f64]>, rows: usize, cols: usize, noise: &lib::noise::NoiseStats, crops: &[usize]) {
    let opts = lib::FilterOptions::default();
    let stop = AtomicBool::new(false);

    let t = Instant::now();
    let gpu = Gpu::new().expect("no GPU adapter");
    let dev = t.elapsed().as_secs_f64();

    let mut sizes: Vec<(String, usize, usize, usize, usize)> = crops
        .iter()
        .filter(|&&s| s <= rows && s <= cols)
        .map(|&s| (format!("{s}x{s} crop"), (rows - s) / 2, (cols - s) / 2, s, s))
        .collect();
    sizes.push((format!("full {rows}x{cols}"), 0, 0, rows, cols));

    let mut first = true;
    println!("| image | outputs | coherence | cold | warm (best of 5) | Mpx/s (warm) |");
    println!("|---|---|---|---|---|---|");
    for (name, r0, c0, h, wd) in &sizes {
        let (zs, cs) = if *h == rows && *wd == cols {
            (std::borrow::Cow::Borrowed(z), coh.map(std::borrow::Cow::Borrowed))
        } else {
            (crop(z, cols, *r0, *c0, *h, *wd).into(), coh.map(|c| crop(c, cols, *r0, *c0, *h, *wd).into()))
        };
        let mut cases = vec![(Outputs::PhaseOnly, "phase", true), (Outputs::All, "all", true), (Outputs::PhaseOnly, "phase", false)];
        if cs.is_none() {
            cases.retain(|c| !c.2);
            cases.push((Outputs::All, "all", false));
        }
        for (out, oname, raster) in cases {
            let c = if raster { cs.as_deref() } else { None };
            let run = || {
                let t = Instant::now();
                drop(std::hint::black_box(lee2020_filter_gpu_planes(w, &zs, c, *h, *wd, noise, &opts, &gpu, out, &stop).unwrap()));
                t.elapsed().as_secs_f64()
            };
            let cold = run() + if first { dev } else { 0.0 };
            let cold_s = if first { format!("{:.0} ms (incl. device {:.0} ms)", 1e3 * cold, 1e3 * dev) } else { format!("{:.1} ms", 1e3 * cold) };
            first = false;
            let warm = (0..5).map(|_| run()).fold(f64::INFINITY, f64::min);
            println!("| {name} | {oname} | {} | {cold_s} | **{:.1} ms** | {:.0} |", if raster { "raster" } else { "local" }, 1e3 * warm, (*h * *wd) as f64 / warm / 1e6);
        }
    }

    if std::env::var("CPU").as_deref() == Ok("0") {
        return;
    }
    if let Some((name, r0, c0, h, wd)) = sizes.iter().rev().nth(1).or(sizes.last()) {
        let zs = crop(z, cols, *r0, *c0, *h, *wd);
        let cs = coh.map(|c| crop(c, cols, *r0, *c0, *h, *wd));
        let best = (0..2)
            .map(|_| {
                let t = Instant::now();
                drop(std::hint::black_box(lib::lee2020_filter_cancellable(w, &zs, cs.as_deref(), *h, *wd, noise, &opts, true, &stop).unwrap()));
                t.elapsed().as_secs_f64()
            })
            .fold(f64::INFINITY, f64::min);
        println!("\nCPU (rayon), {name}, all outputs{}: {:.0} ms ({:.0} Mpx/s, best of 2)",
            if cs.is_some() { ", coherence raster" } else { "" }, 1e3 * best, (*h * *wd) as f64 / best / 1e6);
    }
}
