use lib::{*, model::{v2::*, lee::*}};



fn main() {
    let full: usize = (0..BANK.num_windows()).map(|q| BANK.len(q)).sum::<usize>() * 2;
    println!(
        "N = {N}, w = {W}: {} windows, stored {} B vs {} B for the full table ({:.1}% saved)",
        BANK.num_windows(),
        BANK.stored_bytes(),
        full,
        100.0 * (1.0 - BANK.stored_bytes() as f64 / full as f64)
    );

    for q in [0, 5, 7, 10, 15] {
        let mut pts = Vec::new();
        BANK.for_each(q, |x, y| pts.push((x, y)));
        println!("q = {q:2} ({} pts): {pts:?}\n", BANK.len(q));
    }

    // constant image -> mean must be 1.0
    let img = vec![1.0; 32 * 32];
    println!("mean = {}", BANK.mean_at(3, &img, 32, 32, 16, 16));
}