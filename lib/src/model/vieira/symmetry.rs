//! $D\_4$ reconstruction of a window from its stored half-plane.
//!
//! Every window (fine [`MaskList`](super::MaskList) strips and coarse
//! [`PreMask`](super::PreMask) wedges) is stored as one base point list $B$ whose first
//! element is the origin, followed by points of the half-plane
//! $H = \\{(x, y) : x > 0 \lor (x = 0 \land y > 0)\\}$. A window is rebuilt as
//!
//! $$W = g(B) \cup \big(-g(B \setminus \\{0\\})\big), \qquad g \in \\{\mathrm{id},\ \sigma,\ \rho,\ \rho\sigma\\}$$
//!
//! with the reflection $\sigma(x, y) = (y, x)$ and the rotation $\rho(x, y) = (-y, x)$.
//! $g$ is a const generic of `walk`, so the inner loop has no per-point branch; the
//! runtime choice is made once per window by `dispatch`.
//!
//! Visiting order: first $g(p)$ for $p \in B$, then $-g(p)$ for $p \in B \setminus \\{0\\}$ in
//! reverse, so rows keep ascending.

use super::Point;

/// Which element $g \in D\_4$ rebuilds a window from its stored base list.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// $g = \mathrm{id}$.
    Id,
    /// $g = \sigma$: $(x, y) \mapsto (y, x)$, maps $\theta \mapsto \frac{\pi}{2} - \theta$.
    Reflect,
    /// $g = \rho$: $(x, y) \mapsto (-y, x)$, maps $\theta \mapsto \theta + \frac{\pi}{2}$.
    Rotate,
    /// $g = \rho\sigma$: $(x, y) \mapsto (-x, y)$.
    ReflectRotate,
}

/// $g(p)$ for the compile-time choice of $g$.
#[inline(always)]
fn tf<const REFLECT: bool, const ROTATE: bool>(px: i8, py: i8) -> (i32, i32) {
    let (mut x, mut y) = (px as i32, py as i32);
    if REFLECT {
        core::mem::swap(&mut x, &mut y); // $\sigma$
    }
    if ROTATE {
        (x, y) = (-y, x); // $\rho$
    }
    (x, y)
}

/// Visits $g(B) \cup -g(B \setminus \\{0\\})$; `pts[0]` must be the origin.
#[inline(always)]
pub(crate) fn walk<const REFLECT: bool, const ROTATE: bool>(pts: &[Point<i8>], f: &mut impl FnMut(i32, i32)) {
    for &(px, py) in pts {
        let (x, y) = tf::<REFLECT, ROTATE>(px, py);
        f(x, y);
    }
    for &(px, py) in pts[1..].iter().rev() {
        let (x, y) = tf::<REFLECT, ROTATE>(px, py);
        f(-x, -y); // 180° rotation: the other half-plane
    }
}

/// Runtime selection of the monomorphised [`walk`].
#[inline(always)]
pub(crate) fn dispatch(kind: Kind, pts: &[Point<i8>], f: &mut impl FnMut(i32, i32)) {
    match kind {
        Kind::Id => walk::<false, false>(pts, f),
        Kind::Reflect => walk::<true, false>(pts, f),
        Kind::Rotate => walk::<false, true>(pts, f),
        Kind::ReflectRotate => walk::<true, true>(pts, f),
    }
}
