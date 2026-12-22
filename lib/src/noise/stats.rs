//! Choosing how the filter gets $\psi\_\xi(\vert\rho\vert)$ and $\sigma\_v^2(\vert\rho\vert)$: the
//! distribution and whether a lookup table is used.
//!
//! | distribution | lookup | use | per pixel |
//! |---|---|---|---|
//! | **Lee** (default) | **table** (default) | recommended: exact model for any $L$, $O(1)$ lookup | 27 ns |
//! | Lee | direct | reference: root search + integrals for every query, no interpolation error | ≈ 160 µs |
//! | Gierull | table | **not recommended**: reproduces LInSARRFE | 27 ns |
//! | Gierull | direct | **not recommended**: reproduces LInSARRFE without a table | ≈ 160 µs |
//!
//! Why Gierull is not recommended (see `noise_models.md`): it needs an integer $L \ge 2$, so a
//! non-integer $L$ is rounded, which moves $\psi\_\xi$ by up to 0.14 rad ($L = 3.49 \to 3$); and its
//! tail values are rounding noise (even negative), which matters for anything taking $\ln f$. For
//! an integer $L$ its tables equal Lee's to $10^{-13}$, so it brings no accuracy gain, and with a
//! table no speed gain either. [`NoiseConfig::warnings`] reports this; the Python binding emits it
//! as a `UserWarning`.
//!
//! The table's interpolation error with the default $n = 1024$ intervals is $\le 2.1 \cdot 10^{-10}$ rad
//! on $\psi\_\xi$ and $\le 1.6 \cdot 10^{-10}$ relative on $\sigma\_v^2$ (it falls as $n^{-4}$, see
//! [`NoiseTable`](super::table#grid-size)); [`NoiseConfig::table_size`] chooses $n$, and "direct"
//! removes the error at about 6000× the cost per query.

use super::{table, Gierull, Lee, NoiseTable, PhaseModel};

/// Phase-difference distribution of the noise.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Distribution {
    /// Lee et al. (1994), any real $L > 0$. Recommended.
    #[default]
    Lee,
    /// Gierull (2021), integer $L \ge 2$ (a non-integer $L$ is rounded). Not recommended.
    Gierull,
}

/// How the noise statistics are obtained: the distribution, the number of looks $L$, the sigma
/// proportion $\xi$, whether a lookup table is used, and the $\sigma\_v^2$ convention.
///
/// `NoiseConfig::new(looks)` is Lee with a lookup table, $\xi = 0.9$, $\sigma\_v^2$ as printed in the
/// papers; the builder methods change one setting each:
///
/// ```
/// use insar_phase_filter::noise::{NoiseConfig, Distribution};
/// let recommended = NoiseConfig::new(8.0).build();
/// let reference = NoiseConfig::new(8.0).lookup(false).build(); // exact, slow
/// let linsarrfe = NoiseConfig::new(16.0).distribution(Distribution::Gierull);
/// assert!(!linsarrfe.warnings().is_empty());
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NoiseConfig {
    pub distribution: Distribution,
    pub looks: f64,
    pub xi: f64,
    pub lookup: bool,
    pub normalized: bool,
    /// Table grid intervals $n$; `None` picks per platform
    /// ([`resolved_table_size`](Self::resolved_table_size)).
    pub table_size: Option<usize>,
}

impl NoiseConfig {
    /// Lee, lookup table, $\xi = 0.9$, $\sigma\_v^2$ not normalised.
    ///
    /// # Panics
    ///
    /// If $L \le 0$ or not finite.
    pub fn new(looks: f64) -> Self {
        assert!(looks > 0.0 && looks.is_finite(), "the number of looks must be > 0, got {looks}");
        Self { distribution: Distribution::Lee, looks, xi: 0.9, lookup: true, normalized: false, table_size: None }
    }

    pub fn distribution(mut self, d: Distribution) -> Self {
        self.distribution = d;
        self
    }

    /// Lookup table (`true`, default) or direct computation for every query (`false`).
    pub fn lookup(mut self, lookup: bool) -> Self {
        self.lookup = lookup;
        self
    }

    /// Sigma-range proportion $0 < \xi \le 1$ (default 0.9).
    ///
    /// # Panics
    ///
    /// If $\xi \notin (0, 1]$.
    pub fn xi(mut self, xi: f64) -> Self {
        assert!(xi > 0.0 && xi <= 1.0, "xi must be in (0, 1], got {xi}");
        self.xi = xi;
        self
    }

    /// Divide $\sigma\_v^2$ by $\xi$ (variance of the truncated distribution) instead of the papers'
    /// printed truncated moment.
    pub fn normalized(mut self, normalized: bool) -> Self {
        self.normalized = normalized;
        self
    }

    /// Grid intervals $n \ge 2$ of the lookup table (default: per platform, see
    /// [`resolved_table_size`](Self::resolved_table_size)). The error falls as $n^{-4}$, the build
    /// time grows as $n$.
    ///
    /// # Panics
    ///
    /// If $n \lt 2$.
    pub fn table_size(mut self, n: usize) -> Self {
        assert!(n >= 2, "the table needs at least 2 grid intervals, got {n}");
        self.table_size = Some(n);
        self
    }

    /// The table size used: the one set with [`table_size`](Self::table_size), else
    /// [`NoiseTable::GPU_F32_N`] $= 256$ when the table is for the GPU in plain $f\_{32}$ (`gpu_f32`;
    /// a finer table is below its resolution) and [`NoiseTable::DEFAULT_N`] $= 1024$ otherwise.
    pub fn resolved_table_size(&self, gpu_f32: bool) -> usize {
        self.table_size.unwrap_or(if gpu_f32 { NoiseTable::GPU_F32_N } else { NoiseTable::DEFAULT_N })
    }

    /// The number of looks the model actually uses: $L$ for Lee, $\operatorname{round}(L)$ (at least 2)
    /// for Gierull.
    pub fn effective_looks(&self) -> f64 {
        match self.distribution {
            Distribution::Lee => self.looks,
            Distribution::Gierull => self.looks.round().max(2.0),
        }
    }

    /// Reasons this configuration is not recommended (empty for Lee). Shown to Python users as a
    /// `UserWarning`.
    pub fn warnings(&self) -> Vec<String> {
        let mut w = Vec::new();
        if self.distribution == Distribution::Gierull {
            w.push(
                "the Gierull distribution is not recommended: it equals Lee for integer L (no accuracy \
                 gain), a lookup table removes its speed advantage, and its tail values are rounding \
                 noise (even negative); use the Lee distribution unless reproducing LInSARRFE"
                    .into(),
            );
            if self.effective_looks() != self.looks {
                w.push(format!(
                    "Gierull needs an integer L >= 2: L = {} is rounded to {} (psi_xi can move by up to 0.14 rad)",
                    self.looks,
                    self.effective_looks()
                ));
            }
        }
        w
    }

    fn model(&self) -> Box<dyn PhaseModel> {
        match self.distribution {
            Distribution::Lee => Box::new(Lee::new(self.looks)),
            Distribution::Gierull => Box::new(Gierull::nearest(self.looks)),
        }
    }

    /// Builds the statistics: a [`NoiseTable`] (6–40 ms at the default size) or the direct
    /// evaluator. Same as [`build_for(false)`](Self::build_for).
    pub fn build(&self) -> NoiseStats {
        self.build_for(false)
    }

    /// [`build`](Self::build) with the table size for the target: `gpu_f32` is `true` when the
    /// statistics feed the GPU in plain $f\_{32}$ ([`resolved_table_size`](Self::resolved_table_size)).
    pub fn build_for(&self, gpu_f32: bool) -> NoiseStats {
        let model = self.model();
        let source = if self.lookup {
            Source::Table(NoiseTable::build_with(&*model, self.xi, self.normalized, self.resolved_table_size(gpu_f32)))
        } else {
            Source::Direct(model)
        };
        NoiseStats { config: *self, source }
    }
}

enum Source {
    Table(NoiseTable),
    Direct(Box<dyn PhaseModel>),
}

/// $\psi\_\xi(\vert\rho\vert)$ and $\sigma\_v^2(\vert\rho\vert)$ from a [`NoiseConfig`], by table lookup or
/// direct computation. `Sync`: share one per image across threads.
pub struct NoiseStats {
    config: NoiseConfig,
    source: Source,
}

impl NoiseStats {
    /// The configuration it was built from.
    pub fn config(&self) -> &NoiseConfig {
        &self.config
    }

    /// $\psi\_\xi$ at coherence $\vert\rho\vert$ (clamped to $[0, 0.999]$, as the table).
    pub fn psi_xi(&self, rho: f64) -> f64 {
        match &self.source {
            Source::Table(t) => t.psi_xi(rho),
            Source::Direct(m) => table::psi_xi(&**m, clamp(rho), self.config.xi),
        }
    }

    /// $\sigma\_v^2$ at coherence $\vert\rho\vert$.
    pub fn sigma_v2(&self, rho: f64) -> f64 {
        self.stats(rho).1
    }

    /// $(\psi\_\xi, \sigma\_v^2)$ at coherence $\vert\rho\vert$; the direct mode solves $\psi\_\xi$ once for both.
    pub fn stats(&self, rho: f64) -> (f64, f64) {
        match &self.source {
            Source::Table(t) => (t.psi_xi(rho), t.sigma_v2(rho)),
            Source::Direct(m) => {
                let r = clamp(rho);
                let p = table::psi_xi(&**m, r, self.config.xi);
                (p, table::sigma_v2(&**m, r, p, self.config.xi, self.config.normalized))
            }
        }
    }
}

impl NoiseStats {
    /// The lookup table: its own in table mode; in direct mode one is built (the GPU kernel
    /// cannot run the root search and integrals per pixel, so it always interpolates).
    #[cfg(feature = "gpu")]
    pub(crate) fn table(&self) -> std::borrow::Cow<'_, NoiseTable> {
        match &self.source {
            Source::Table(t) => std::borrow::Cow::Borrowed(t),
            Source::Direct(m) => std::borrow::Cow::Owned(NoiseTable::build_with(
                &**m,
                self.config.xi,
                self.config.normalized,
                self.config.resolved_table_size(false),
            )),
        }
    }
}

/// Same domain as the table: $\vert\rho\vert \in [0, 0.999]$.
fn clamp(rho: f64) -> f64 {
    rho.abs().min(NoiseTable::RHO_MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_lee_with_lookup() {
        let c = NoiseConfig::new(8.0);
        assert_eq!((c.distribution, c.lookup, c.xi, c.normalized), (Distribution::Lee, true, 0.9, false));
        assert!(c.warnings().is_empty());
    }

    /// Lookup and direct agree to the table's interpolation error, for both distributions; Gierull
    /// with integer L gives Lee's values.
    #[test]
    fn lookup_matches_direct() {
        for d in [Distribution::Lee, Distribution::Gierull] {
            let c = NoiseConfig::new(8.0).distribution(d);
            let (t, x) = (c.build(), c.lookup(false).build());
            for rho in [0.0, 0.2, 0.55, 0.9, 0.99, 0.999, 1.0] {
                let (a, b) = (t.stats(rho), x.stats(rho));
                assert!((a.0 - b.0).abs() < 3e-10 && (a.1 - b.1).abs() < 3e-10 * b.1, "{d:?} rho={rho}: {a:?} vs {b:?}");
                assert_eq!(x.psi_xi(rho), b.0);
            }
        }
        let lee = NoiseConfig::new(8.0).lookup(false).build();
        let gie = NoiseConfig::new(8.0).distribution(Distribution::Gierull).lookup(false).build();
        assert!((lee.psi_xi(0.7) - gie.psi_xi(0.7)).abs() < 1e-12);
    }

    #[test]
    fn gierull_warns_and_rounds() {
        let c = NoiseConfig::new(3.49).distribution(Distribution::Gierull);
        let w = c.warnings();
        assert_eq!(w.len(), 2, "{w:?}");
        assert!(w[0].contains("not recommended") && w[1].contains("rounded to 3"));
        assert_eq!(c.effective_looks(), 3.0);
        assert_eq!(NoiseConfig::new(16.0).distribution(Distribution::Gierull).warnings().len(), 1);
        // the rounding is real: it changes psi_xi relative to Lee at 3.49
        let (g, l) = (c.build(), NoiseConfig::new(3.49).build());
        assert!((g.psi_xi(0.5) - l.psi_xi(0.5)).abs() > 0.1);
    }

    #[test]
    fn normalized_divides_by_xi() {
        let a = NoiseConfig::new(4.0).build();
        let b = NoiseConfig::new(4.0).normalized(true).build();
        assert!((b.sigma_v2(0.6) - a.sigma_v2(0.6) / 0.9).abs() < 1e-12);
    }
}
