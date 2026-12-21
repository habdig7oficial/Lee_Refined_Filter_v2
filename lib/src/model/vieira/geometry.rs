// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------


use core::f64::consts::PI;

/// total_windows $= m = 2 \cdot (N - 1)$
pub const fn total_windows(n: usize) -> usize {
    assert!(n >= 2, "N must be at least 2");
    2 * (n - 1)
}

/// Number of masks that must actually be stored: q = 0..=$\frac{(N-1)}{2} (0 \in [0, \frac\pi4])$.
pub const fn stored_masks(n: usize) -> usize {
    assert!(
        n >= 3 && n % 2 == 1 && n <= 255,
        "N must be odd and in 3..=255"
    );
    (n - 1) / 2 + 1
}

/// Window coordinates run over $-\lfloor N/2 \rfloor, \dots, \lfloor N/2 \rfloor$.
pub const fn half_extent<const N: usize>() -> i32 {
    (N / 2) as i32
}

/// Angle of stored mask `idx`: $idx \cdot \frac{\pi}{m}$.
pub const fn stored_angle(n: usize, idx: usize) -> f64 {
    (idx as f64) * PI / (total_windows(n) as f64)
}

/// Strip membership (small epsilon so boundary ties are kept consistently).
pub const fn in_strip(x: i32, y: i32, s: f64, c: f64, w: f64) -> bool {
    let d = (x as f64) * s - (y as f64) * c;
    let d = if d < 0.0 { -d } else { d };
    d <= w / 2.0 + 1e-9
}

/// One half-plane of \mathbb{Z}^2 \ {0}; the other half is the 180° rotation of it.
pub const fn is_half(x: i32, y: i32) -> bool {
    x > 0 || (x == 0 && y > 0)
}

/// Side of the omnidirectional window of (Lee et al., 2020), Fig. 3: a $5 \times 5$ square.
pub const OMNI_SIZE: usize = 5;

/// $\vert \Omega \vert = 5^2$ points of the omnidirectional window
/// $\Omega = [-2, 2]^2 \cap \mathbb{Z}^2$.
pub const OMNI_LEN: usize = OMNI_SIZE * OMNI_SIZE;

/// Half extent of $\Omega$: offsets run over $-2..=2$.
pub const OMNI_HALF: i32 = (OMNI_SIZE / 2) as i32;
