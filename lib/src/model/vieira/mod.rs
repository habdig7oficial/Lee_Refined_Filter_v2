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
//! | [`premask`] | 4 coarse sector windows, closed-form geometry, shared-point atoms |
//! | [`coarse`] | per-pixel and whole-image [`PreMask::narrow_down`] (re-exported from [`crate::model::coarse`]) |
//! | [`refine`] | IDW refinement of the window angle (eqs. 8–11), [`max_map`] (re-exported from [`crate::model::refine`]) |
//! | [`select`] | directional vs. $5 \times 5$ omnidirectional window per centre, [`Selected`] (re-exported from [`crate::model::select`]) |
//! | [`window`] | [`Window`], [`make_window!`](crate::make_window), predefined $9 \times 9$ / $11 \times 11$ |
//! | [`adaptive`] | strips of several widths and [`Adaptive`]: the MMSE strip width per centre |
//!
//! Everything is re-exported here, so `use insar_phase_filter::model::vieira::*` keeps working. The stages
//! ([`coarse`], [`refine`], [`select`]) are generic over
//! [`WindowSet`](crate::model::windows::WindowSet) and live in [`crate::model`]; [`MaskList`]
//! and [`PreMask`] keep their methods as wrappers.
//!
//! Needs Rust Nightly (floating point and generics in `const fn`).

pub mod adaptive;
pub mod cck;
pub mod geometry;
pub mod mask_list;
pub mod premask;
pub mod symmetry;
pub mod window;
pub use super::{coarse, refine, select};

pub use adaptive::{Adaptive, ADAPTIVE11, ADAPTIVE9, DEFAULT_INDEX, FIXED11, FIXED9, STRIPS11, STRIPS9, STRIP_WIDTHS};
pub use cck::*;
pub use coarse::Narrowed;
pub use mask_list::*;
pub use premask::*;
pub use refine::*;
pub use select::*;
pub use symmetry::Kind;
pub use window::*;

/// Alias to $(T, T)$, a lattice offset $(\Delta x, \Delta y)$.
pub type Point<T> = (T, T);
