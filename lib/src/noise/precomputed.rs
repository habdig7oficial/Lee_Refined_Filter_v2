//! Precomputed Chebyshev noise tables, embedded in the library: Lee, $\xi = 0.9$, unnormalised, for
//! the common numbers of looks [`LOOKS`] ($L = 1..32$ and 36, 40, 45, 48, 50, 60, 64, 80, 90, 100,
//! 120, 128).
//!
//! [`NoiseConfig::build`](super::NoiseConfig::build) reads one of these instead of solving the
//! ≈ 500 points of a [Chebyshev table](super::table#chebyshev-table) (5–45 ms natively, about ten
//! times more in wasm); decoding takes microseconds. They are the very tables
//! [`NoiseTable::build`] produces: the generator, `cargo run --release -p app --example
//! noise_tables -- --write`, builds them with the library itself, `--check` compares the
//! embedded file with a fresh build, and the test `precomputed_matches_runtime` checks a few on
//! every `cargo test`. Rerun `--write` after any change to the pdf, the solves or the table.
//!
//! The data are in `precomputed/lee_xi0.9.bin` (little-endian): `NTPK`, `u32` version (1), `u32`
//! count, then per table `f64` $L$, `u32` byte length and the table's
//! [`to_bytes`](NoiseTable::to_bytes). Behind the `precomputed-tables` feature (on by default; the
//! wasm binding forwards it), without which [`lee`] always returns `None`.

use super::{Lee, NoiseTable};
use std::sync::OnceLock;

/// The $\xi$ of the embedded tables.
pub const XI: f64 = 0.9;

/// The embedded $L$.
pub const LOOKS: &[f64] = &[
    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0,
    24.0, 25.0, 26.0, 27.0, 28.0, 29.0, 30.0, 31.0, 32.0, 36.0, 40.0, 45.0, 48.0, 50.0, 60.0, 64.0, 80.0, 90.0, 100.0, 120.0, 128.0,
];

const MAGIC: &[u8; 4] = b"NTPK";
const VERSION: u32 = 1;

#[cfg(feature = "precomputed-tables")]
static DATA: &[u8] = include_bytes!("precomputed/lee_xi0.9.bin");
#[cfg(not(feature = "precomputed-tables"))]
static DATA: &[u8] = &[];

/// The embedded file, or empty without the feature (or before the generator first ran).
pub fn data() -> &'static [u8] {
    DATA
}

/// Byte range of each embedded table, by $L$: parsed once, on first use.
fn index() -> &'static [(f64, std::ops::Range<usize>)] {
    static INDEX: OnceLock<Vec<(f64, std::ops::Range<usize>)>> = OnceLock::new();
    INDEX.get_or_init(|| parse_index(DATA).unwrap_or_default())
}

/// The table ranges of a pack, or an error if it is malformed. An empty pack has none.
pub fn parse_index(b: &[u8]) -> Result<Vec<(f64, std::ops::Range<usize>)>, String> {
    if b.is_empty() {
        return Ok(Vec::new());
    }
    let u32_at = |i: usize| b.get(i..i + 4).map(|s| u32::from_le_bytes(s.try_into().unwrap())).ok_or("truncated noise table pack");
    if b.get(0..4) != Some(MAGIC) || u32_at(4)? != VERSION {
        return Err("not a version-1 noise table pack".into());
    }
    let count = u32_at(8)? as usize;
    let (mut at, mut out) = (12usize, Vec::with_capacity(count));
    for _ in 0..count {
        let l = b.get(at..at + 8).map(|s| f64::from_le_bytes(s.try_into().unwrap())).ok_or("truncated noise table pack")?;
        let len = u32_at(at + 8)? as usize;
        at += 12;
        if at + len > b.len() {
            return Err("truncated noise table pack".into());
        }
        out.push((l, at..at + len));
        at += len;
    }
    Ok(out)
}

/// The embedded table for Lee with $L$ = `looks` and $\xi$ = `xi`, if there is one (`xi` must be
/// exactly [`XI`] and `looks` one of [`LOOKS`]), with `normalized` applied at lookup.
pub fn lee(looks: f64, xi: f64, normalized: bool) -> Option<NoiseTable> {
    if xi != XI {
        return None;
    }
    let (_, r) = index().iter().find(|(l, _)| *l == looks)?;
    NoiseTable::from_bytes(&DATA[r.clone()], normalized).ok().map(|(t, _)| t)
}

/// Builds the pack for [`LOOKS`] at [`XI`] with the current code (what the generator writes).
pub fn generate() -> Vec<u8> {
    let mut v = Vec::new();
    v.extend_from_slice(MAGIC);
    v.extend_from_slice(&VERSION.to_le_bytes());
    v.extend_from_slice(&(LOOKS.len() as u32).to_le_bytes());
    for &l in LOOKS {
        let t = NoiseTable::build(&Lee::new(l), XI, false).to_bytes().expect("a Chebyshev table");
        v.extend_from_slice(&l.to_le_bytes());
        v.extend_from_slice(&(t.len() as u32).to_le_bytes());
        v.extend_from_slice(&t);
    }
    v
}
