//! Leave-one-out switches of the GPU optimizations, for the benchmark of the article
//! (`experiments/gpu_ablation`). Public only with feature `ablation`; without it every switch is
//! the constant "on" ([`GpuAblation::NONE`]) and the checks in [`super`] compile away.
//!
//! Each bit puts back the form an optimization replaced (`notes/optimizations.md`):
//!
//! | bit | optimization | switched off |
//! |---|---|---|
//! | [`G3`](GpuAblation::G3) | §3 $e^{j\psi} = z / \vert z \vert$ on the device | phasors (df64: and $\psi$) computed on the host and uploaded |
//! | [`G13`](GpuAblation::G13) | §13/23 separable $\mathrm{Max}\_c$ (`max_rows`) | the direct $N \times N$ maximum in `refine_select` |
//! | [`G16`](GpuAblation::G16) | §16 coarse map kept on the device | the map read back after `coarse_step` and uploaded again |
//! | [`G22A`](GpuAblation::G22A) | §22 buffer pool | new buffers on every call |
//! | [`G23A`](GpuAblation::G23A) | §23 generated atom sums | the generic loop over the atom lists |
//! | [`G23B`](GpuAblation::G23B) | §23 unrolled IDW, literal weights | the generic IDW loop over the table |
//! | [`G23C`](GpuAblation::G23C) | §23 generated revision network ($K \le 5$) | rank counting, as for $K \ge 7$ |
//! | [`G24A`](GpuAblation::G24A) | §24 compiled MMSE strips (`mmse_points`, $f\_{32}$, one width) | the generic window loop |
//! | [`G24B`](GpuAblation::G24B) | §24 bands pipelined | the largest bands, each read back before the next |
//!
//! The planar output of §22 has no switch: the record-format MMSE output it replaced no longer
//! exists. Every switch but those of [`GpuAblation::ROUNDING`] leaves the result bit-identical
//! (the maximum does not round, and the generated and generic code add the same terms in the same
//! order). G3 rounds the phasors on the host ($f\_{64}$ there, then $f\_{32}$ or df64) and G23c's
//! rank counting adds the trimmed values in window order instead of sorted order; in df64, G23a's
//! generic loop adds one more df64 term ($0$) per atom. The benchmark records these differences.

use num_complex::Complex;
use num_traits::Float;

use super::df64;

/// Bit set of GPU optimizations switched off ([`super::Gpu::set_ablation`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct GpuAblation(pub u16);

#[cfg_attr(not(feature = "ablation"), allow(dead_code))]
impl GpuAblation {
    /// Every optimization on: the library.
    pub const NONE: Self = Self(0);
    pub const G3: u16 = 1 << 0;
    pub const G13: u16 = 1 << 1;
    pub const G16: u16 = 1 << 2;
    pub const G22A: u16 = 1 << 3;
    pub const G23A: u16 = 1 << 4;
    pub const G23B: u16 = 1 << 5;
    pub const G23C: u16 = 1 << 6;
    pub const G24A: u16 = 1 << 7;
    pub const G24B: u16 = 1 << 8;
    /// The switches that may change the result by rounding: G3 (phasors rounded on the host),
    /// G23a in df64 (the generated sum of an atom starts from its first term, the generic loop
    /// from $0$ + it: one df64 addition, which renormalises, fewer; exact in $f\_{32}$) and G23c
    /// (rank counting adds the trimmed values in window order, the network in sorted order).
    pub const ROUNDING: u16 = Self::G3 | Self::G23A | Self::G23C;
    /// `(id, bit, name)` of every switch, in the order of `notes/optimizations.md`.
    pub const ITEMS: [(&'static str, u16, &'static str); 9] = [
        ("G3", Self::G3, "Phasors on the device"),
        ("G13", Self::G13, "Separable max map"),
        ("G16", Self::G16, "Coarse map kept on the device"),
        ("G22a", Self::G22A, "Buffer pool"),
        ("G23a", Self::G23A, "Generated atom sums"),
        ("G23b", Self::G23B, "Unrolled IDW, literal weights"),
        ("G23c", Self::G23C, "Generated revision network"),
        ("G24a", Self::G24A, "Compiled MMSE strips"),
        ("G24b", Self::G24B, "Pipelined bands"),
    ];

    /// Only optimization `bit` switched off.
    pub const fn only(bit: u16) -> Self {
        Self(bit)
    }

    /// Whether optimization `bit` is switched off.
    #[inline(always)]
    pub const fn off(self, bit: u16) -> bool {
        self.0 & bit != 0
    }
}

/// `refine_select` with $\mathrm{Max}\_c$ taken directly over the $(2e + 1)^2$ valid neighbours
/// instead of over the row maxima of `max_rows` (exact either way: the maximum does not round).
/// `rmax` stays referenced, so the derived bind group layout does not change.
pub(super) fn direct_max(src: &str, df: bool) -> String {
    let (old, new) = if df {
        (
            "    var mx = vec2<f32>(-1.0, 0.0);\n    for (var y = y0; y <= y1; y = y + 1u) {\n        mx = df_max(mx, rmax[y * P.out_c + c]);\n    }\n",
            "    var mx = vec2<f32>(-1.0, 0.0);\n    _ = arrayLength(&rmax);\n    for (var y = y0; y <= y1; y = y + 1u) {\n        for (var x = x0; x <= x1; x = x + 1u) {\n            mx = df_max(mx, coarse[y * P.out_c + x].mag);\n        }\n    }\n",
        )
    } else {
        (
            "    var mx = -1.0;\n    for (var y = y0; y <= y1; y = y + 1u) {\n        mx = max(mx, rmax[y * P.out_c + c]);\n    }\n",
            "    var mx = -1.0;\n    _ = arrayLength(&rmax);\n    for (var y = y0; y <= y1; y = y + 1u) {\n        for (var x = x0; x <= x1; x = x + 1u) {\n            mx = max(mx, coarse[y * P.out_c + x].mag);\n        }\n    }\n",
        )
    };
    assert_eq!(src.matches(old).count(), 1, "refine_select's max loop changed: update gpu::ablation::direct_max");
    src.replace(old, new)
}

/// The `phasor` pass on the host, for input pixels `z`: $e^{j\psi}$ as the device's `u`
/// ($f\_{32}$: `vec2<f32>`, the shader's scaling by $\max(\vert\Re z\vert, \vert\Im z\vert)$ in
/// $f\_{32}$; df64: $z / \vert z \vert$ in $f\_{64}$, split into `(re.h, im.h, re.l, im.l)`) and, in
/// df64, $\psi = \operatorname{atan2}(\Im z, \Re z)$ as `(h, l)`. $z = 0$ gives $1$ and $\psi = 0$.
pub(super) fn host_phasors<T: Float>(z: &[Complex<T>], df: bool) -> (Vec<u8>, Vec<u8>) {
    let mut u = Vec::with_capacity(z.len() * if df { 16 } else { 8 });
    let mut psi = Vec::with_capacity(if df { z.len() * 8 } else { 0 });
    for v in z {
        if df {
            let (re, im) = (v.re.to_f64().unwrap_or(f64::NAN), v.im.to_f64().unwrap_or(f64::NAN));
            let r = re.hypot(im);
            let (ur, ui, p) = if r == 0.0 { (1.0, 0.0, 0.0) } else { (re / r, im / r, im.atan2(re)) };
            let ([rh, rl], [ih, il]) = (df64::split(ur), df64::split(ui));
            u.extend([rh, ih, rl, il].into_iter().flat_map(f32::to_ne_bytes));
            psi.extend(df64::split(p).into_iter().flat_map(f32::to_ne_bytes));
        } else {
            let (re, im) = (v.re.to_f32().unwrap_or(f32::NAN), v.im.to_f32().unwrap_or(f32::NAN));
            let a = re.abs().max(im.abs());
            let (ur, ui) = if a == 0.0 {
                (1.0f32, 0.0f32)
            } else {
                let (sr, si) = (re / a, im / a);
                let l = (sr * sr + si * si).sqrt();
                (sr / l, si / l)
            };
            u.extend([ur, ui].into_iter().flat_map(f32::to_ne_bytes));
        }
    }
    (u, psi)
}
