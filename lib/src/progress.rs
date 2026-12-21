//! Debug-only progress reporting (feature `progress`), printed to stderr.
//!
//! For a set $P$ of processed centres it reports the sector histogram
//! $h\_s = \vert \\{ p \in P : s(p) = s \\} \vert$, $s \in \\{0, 1, 2, 3\\}$, and the magnitude
//! statistics of $\vert \langle e^{j\psi\_z} \rangle \vert\_{max}$: $\min$, $\max$ and the mean
//! $\frac{1}{\vert P \vert} \sum\_{p \in P} \vert \langle e^{j\psi\_z} \rangle \vert\_{max}(p)$.

use crate::model::vieira::{Narrowed, PRE_WINDOWS};
use std::fmt;

/// Sector histogram and magnitude statistics of a set of [`Narrowed`] results.
#[derive(Clone, Copy, Debug)]
pub struct Stats {
    /// $h\_s$, number of centres whose winning sector is $s$.
    pub sectors: [usize; PRE_WINDOWS],
    /// $\sum \vert \langle e^{j\psi\_z} \rangle \vert\_{max}$.
    pub sum: f64,
    pub min: f64,
    pub max: f64,
}

impl Default for Stats {
    fn default() -> Self {
        Self { sectors: [0; PRE_WINDOWS], sum: 0.0, min: f64::INFINITY, max: f64::NEG_INFINITY }
    }
}

impl Stats {
    /// Number of centres $\vert P \vert = \sum\_s h\_s$.
    pub fn count(&self) -> usize {
        self.sectors.iter().sum()
    }

    pub fn push(&mut self, n: &Narrowed) {
        self.sectors[n.sector] += 1;
        self.sum += n.magnitude;
        self.min = self.min.min(n.magnitude);
        self.max = self.max.max(n.magnitude);
    }

    /// $P = P\_1 \cup P\_2$ (disjoint).
    pub fn merge(&mut self, o: &Stats) {
        for s in 0..PRE_WINDOWS {
            self.sectors[s] += o.sectors[s];
        }
        self.sum += o.sum;
        self.min = self.min.min(o.min);
        self.max = self.max.max(o.max);
    }

    pub fn of<'a>(it: impl IntoIterator<Item = &'a Narrowed>) -> Self {
        let mut s = Self::default();
        it.into_iter().for_each(|n| s.push(n));
        s
    }
}

impl fmt::Display for Stats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let n = self.count();
        if n == 0 {
            return write!(f, "sectors [-] |mean| -");
        }
        write!(
            f,
            "sectors {:?} |mean| min {:.4} avg {:.4} max {:.4}",
            self.sectors,
            self.min,
            self.sum / n as f64,
            self.max
        )
    }
}
