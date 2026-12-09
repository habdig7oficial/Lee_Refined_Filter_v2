use lib::{*, model::{vieira::{*, window9x9::*}, lee::*}};



fn main() {
    let full: usize = (0..window9x9::MASKS.num_windows()).map(|q| window9x9::MASKS.len(q)).sum::<usize>() * 2;
    println!(
        "N = {N}, w = {W}: {} windows, stored {} B vs {} B for the full table ({:.1}% saved)",
        window9x9::MASKS.num_windows(),
        window9x9::MASKS.stored_bytes(),
        full,
        100.0 * (1.0 - window9x9::MASKS.stored_bytes() as f64 / full as f64)
    );

    for q in [0, 5, 7, 10, 15] {
        let mut pts = Vec::new();
        window9x9::MASKS.iter_win(q, |x, y| pts.push((x, y)));
        println!("q = {q:2} ({} pts): {pts:?}\n", window9x9::MASKS.len(q));
    }

    // constant image -> mean must be 1.0
    //let img = vec![1.0; 32 * 32];
    //println!("mean = {}", window9x9::MASKS.mean_at(3, &img, 32, 32, 16, 16));
}