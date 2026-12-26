//! Writes or checks the precomputed noise tables embedded in the library
//! ([`lib::noise::precomputed`]):
//!
//! ```sh
//! cargo run --release -p app --example noise_tables -- --write   # regenerate the file
//! cargo run --release -p app --example noise_tables -- --check   # compare with a fresh build
//! ```
//!
//! `--write` builds the Lee, $\xi = 0.9$ Chebyshev table of every $L$ in
//! [`LOOKS`](lib::noise::precomputed::LOOKS) with the library's own [`NoiseTable::build`] and
//! writes `lib/src/noise/precomputed/lee_xi0.9.bin`; rebuild the library afterwards to embed it.
//! `--check` (the default) rebuilds them and reports, per $L$, whether the embedded table is
//! bit-identical, else its largest relative difference on 4000 coherences; it exits with status 1
//! if any table is missing or differs by more than $10^{-14}$.
use lib::noise::{precomputed, Lee, NoiseTable};
use std::time::Instant;

const PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../lib/src/noise/precomputed/lee_xi0.9.bin");

fn main() {
    let write = std::env::args().any(|a| a == "--write");
    if write {
        let t = Instant::now();
        let pack = precomputed::generate();
        std::fs::write(PATH, &pack).expect("cannot write the table file");
        println!("wrote {} tables, {} bytes, in {:.2} s to {PATH}", precomputed::LOOKS.len(), pack.len(), t.elapsed().as_secs_f64());
        println!("rebuild the library to embed it");
        return;
    }
    let embedded = precomputed::data();
    let index = precomputed::parse_index(embedded).expect("malformed embedded pack");
    println!("embedded: {} tables, {} bytes", index.len(), embedded.len());
    let mut bad = 0;
    for &l in precomputed::LOOKS {
        let Some(e) = precomputed::lee(l, precomputed::XI, false) else {
            println!("L = {l:>5}: MISSING");
            bad += 1;
            continue;
        };
        let f = NoiseTable::build(&Lee::new(l), precomputed::XI, false);
        if e.to_bytes() == f.to_bytes() {
            println!("L = {l:>5}: identical ({} intervals)", e.intervals());
            continue;
        }
        let mut worst = 0.0f64;
        for k in 0..=4000 {
            let rho = (k as f64 / 4000.0 * NoiseTable::RHO_MAX.asin()).sin();
            let (a, b) = (e.stats(rho), f.stats(rho));
            worst = worst.max(((a.0 - b.0) / b.0).abs()).max(((a.1 - b.1) / b.1).abs());
        }
        let ok = worst <= 1e-14;
        println!("L = {l:>5}: differs, max relative {worst:.1e}{}", if ok { "" } else { "  <-- regenerate with --write" });
        bad += !ok as i32;
    }
    std::process::exit((bad > 0) as i32);
}
