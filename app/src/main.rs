use lib::{*, model::{vieira::*, lee::*}};
use lib::parallel::{Device, narrow_down_burn};
use ndarray::Array2;
use num_complex::Complex64;
use std::time::{Duration, Instant};

/// Best of `reps` runs of `f` (after one warm-up run).
fn best_of<R>(reps: usize, mut f: impl FnMut() -> R) -> Duration {
    std::hint::black_box(f());
    (0..reps).map(|_| { let t = Instant::now(); std::hint::black_box(f()); t.elapsed() }).min().unwrap()
}

/// Quick comparison of `narrow_down` single thread / CPU (rayon) / GPU (Burn, wgpu)
/// on an $S \times S$ fringe image. For statistically sound numbers use `cargo bench -p app`.
fn quick_bench() {
    let pre = &WINDOW11X11.pre;
    let gpu = Device::wgpu(Default::default());
    println!("narrow_down 11x11 (best of 3, GPU includes upload + readback)");
    println!("{:>6} | {:>13} | {:>13} | {:>13}", "size", "single_thread", "cpu", "gpu");
    for size in [256usize, 1024, 2048] {
        let z = Array2::from_shape_fn((size, size), |(y, x)| Complex64::from_polar(1.0, 0.8 * x as f64 - 0.3 * y as f64));
        let t1 = best_of(3, || pre.narrow_down_all(&z));
        let tc = best_of(3, || pre.narrow_down_par(&z, DEFAULT_BLOCK));
        let tg = best_of(3, || narrow_down_burn(&*WINDOW11X11, &z, &gpu));
        println!("{size:>6} | {:>13.3?} | {:>13.3?} | {:>13.3?}", t1, tc, tg);
    }
    println!();
}



fn main() {
    quick_bench();

    let full: usize = (0..WINDOW11X11.num_windows()).map(|q| WINDOW11X11.len(q)).sum::<usize>() * 2;
    println!(
        "N = {}, w = {}: {} windows, stored {} B vs {} B for the full table ({:.1}% saved)",
        WINDOW11X11.dim(),
        WINDOW11X11.w(),
        WINDOW11X11.num_windows(),
        WINDOW11X11.stored_bytes(),
        full,
        100.0 * (1.0 - WINDOW11X11.stored_bytes() as f64 / full as f64)
    );

    /*
    for q in 0..WINDOW11X11.num_windows() {
        let mut pts = Vec::new();
        WINDOW11X11.iter_win(q, |x, y| pts.push((x, y)));
        println!("q = {q:2} ({} pts): {pts:?}\n", WINDOW11X11.len(q));
    }*/

    let mut windows_res: [i32; WINDOW11X11.num_windows()] = [0; WINDOW11X11.num_windows()];
    //WINDOW11X11.iter_works(&mut windows_res, |x, y, res| *res += 1);

    //println!("{:?}", WINDOW11X11.iter_all(|x, y| print!("({x}, {y}), ")));
    println!("{:?}", windows_res);
    println!("{}", windows_res.iter().max().unwrap());

    //println!("{:?}", WINDOW11X11.pre.iter_all(|x, y| print!("({x}, {y}), ")));

    // constant image -> mean must be 1.0
    //let img = vec![1.0; 32 * 32];
    //println!("mean = {}", WINDOW11X11.mean_at(3, &img, 32, 32, 16, 16));


    /// docs

    let mut points: Vec<Point<i8>> = vec![];
    for i in 0..WINDOW11X11.num_windows() {
        WINDOW11X11.iter_win(i, |x, y| points.push((x as i8, y as i8)));
        println!("{:?}\n", points);

        points.clear();
    }
}