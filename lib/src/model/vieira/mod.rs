//! Implements the algorithm improvement of [(Vieira et al., 2026)](https://doi.org/10.5281/zenodo.22985225):
//! directional masks for the refined Lee filter, built at compile time and stored using
//! $D\_4$ symmetry.
//!
//! For an odd $N$ (window centred on the origin, $e = \lfloor N/2 \rfloor$) the fine windows
//! are the strips
//!
//! $$S\_1(\theta) = \\{ (x, y) \in [-e, e]^2 \cap \mathbb{Z}^2 : \vert x \sin\theta - y \cos\theta \vert \le \tfrac{w}{2} \\}$$
//!
//! Symmetries used:
//!   * $180°$ rotation $(x, y) \mapsto (-x, -y)$: every window is point-symmetric, so only one
//!     half-plane is stored; the origin is stored once, as the first point of every list.
//!   * reflection $\sigma(x, y) = (y, x)$: maps $\theta \mapsto \frac{\pi}{2} - \theta$, so only
//!     $\theta \in [0, \frac{\pi}{4}]$ is stored ($q = 0..=\frac{N-1}{2}$).
//!   * rotation $\rho(x, y) = (-y, x)$: maps $\theta \mapsto \theta + \frac{\pi}{2}$, i.e.
//!     $q \mapsto q + (N - 1)$.
//!
//! # Submodules
//!
//! | module | contents |
//! |---|---|
//! | [`geometry`] | strip membership, window counts and angles |
//! | [`symmetry`] | the $D\_4$ walk rebuilding a window from its stored half-plane |
//! | [`cck`] | radial $C\_{ck}$ distance-weight table |
//! | [`mask_list`] | fine windows $S\_1(\theta\_q)$: const passes, [`MaskList`], [`mask_list!`](crate::mask_list) |
//! | [`premask`] | 4 coarse sector windows, closed-form geometry, per-pixel [`PreMask::narrow_down`] |
//! | [`image`] | whole-image `narrow_down` (sequential / tiled parallel, cancellable) |
//! | [`refine`] | IDW refinement of the window angle (eqs. 8–11), [`max_map`] |
//! | [`select`] | directional vs. $5 \times 5$ omnidirectional window per centre, [`Selected`] |
//! | [`window`] | [`Window`], [`make_window!`](crate::make_window), predefined $9 \times 9$ / $11 \times 11$ |
//!
//! Everything is re-exported here, so `use lib::model::vieira::*` keeps working.
//!
//! Needs Rust Nightly (floating point and generics in `const fn`).

pub mod cck;
pub mod geometry;
pub mod image;
pub mod mask_list;
pub mod premask;
pub mod refine;
pub mod select;
pub mod symmetry;
pub mod window;

pub use cck::*;
pub use mask_list::*;
pub use premask::*;
pub use refine::*;
pub use select::*;
pub use symmetry::Kind;
pub use window::*;

/// Alias to $(T, T)$, a lattice offset $(\Delta x, \Delta y)$.
pub type Point<T> = (T, T);
