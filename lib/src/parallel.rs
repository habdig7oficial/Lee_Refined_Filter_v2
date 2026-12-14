//! Data-parallel versions of [`crate::interferogram::gen_phase`] and [`crate::e_pow_phase`]
//! built on [Burn](https://burn.dev) (feature `burn`, GPU with feature `gpu`).
//!
//! Both maps are purely element-wise, so every pixel $(k_x, k_y)$ is independent:
//!
//! $$\psi(k_x, k_y) = \operatorname{atan2}\big(\Im z(k_x, k_y),\ \Re z(k_x, k_y)\big) \in (-\pi, \pi]$$
//!
//! $$e^{j\psi(k_x, k_y)} = \cos\psi(k_x, k_y) + j \sin\psi(k_x, k_y)$$
//!
//! which is an embarrassingly parallel workload of $\mathcal{O}(1)$ work per pixel and
//! $\mathcal{O}(\text{rows} \cdot \text{cols})$ total work, evaluated here as one Burn kernel per
//! operation on the chosen [`Device`].
//!
//! Burn tensors have no complex dtype, so a complex image $z \in \mathbb{C}^{R \times C}$ is
//! uploaded as two real tensors $\Re z, \Im z \in \mathbb{R}^{R \times C}$, and
//! $e^{j\psi}$ is read back as one tensor in $\mathbb{R}^{R \times C \times 2}$ whose last axis is
//! $(\cos\psi, \sin\psi)$, i.e. the memory layout of [`Complex<T>`].
//!
//! # Devices
//!
//! * [`Device::flex()`]: pure-Rust CPU backend, multi-threaded (feature `burn`).
//! * [`Device::wgpu`]: GPU through Metal / Vulkan / DX12 (feature `gpu`).
//! * [`default_device`]: the GPU when the `gpu` feature is on and an adapter is found,
//!   the CPU otherwise (override with the `BURN_DEVICE` environment variable).
//!
//! # Precision
//!
//! The computation runs in the dtype of `T` ($f_{32}$ or $f_{64}$). Most GPUs (Metal included)
//! have no $f_{64}$ support, so use `T = f32` there. GPU transcendental functions are
//! approximations: expect an absolute error of order $10^{-6}$ against the sequential
//! version for $f_{32}$, not bit-exact results.

use burn::tensor::{module::conv2d, ops::ConvOptions, DType, Element, Int, Tensor, TensorData};
use ndarray::{Array2, ArrayBase, Data, Ix2};
use num_complex::{Complex, Complex64};

use crate::model::vieira::{MaskList, Narrowed, PreMask, Selected, PRE_WINDOWS, geometry::OMNI_LEN, mask_list::iter_omni};
use num_traits::float::Float;

pub use burn::tensor::Device;

/// Device picked by Burn: GPUs before CPUs, unless `BURN_DEVICE` names one.
pub fn default_device() -> Device {
    Device::default()
}

/// Creation options for a tensor of element type `T` on `device`.
#[inline]
fn opts<T: Element>(device: &Device) -> (&Device, DType) {
    (device, T::dtype())
}

/// Parallel [`crate::interferogram::gen_phase`]:
/// $\psi = \operatorname{atan2}(\Im z, \Re z)$ for every pixel, on `device`.
///
/// `arr` is the row-major image $z$ of shape $(\text{rows}, \text{cols})$.
///
/// # Panics
///
/// If $\vert arr \vert \neq \text{rows} \cdot \text{cols}$ (same contract as the sequential version).
pub fn gen_phase<T: Float + Element>(
    arr: &[Complex<T>],
    rows: usize,
    cols: usize,
    device: &Device,
) -> Array2<T> {
    assert_eq!(arr.len(), rows * cols, "Array dimensions do not match input lenght");
    if arr.is_empty() {
        return Array2::from_shape_vec((rows, cols), Vec::new()).unwrap();
    }

    // $\Re z$ and $\Im z$ as two $R \times C$ tensors.
    let (re, im): (Vec<T>, Vec<T>) = arr.iter().map(|z| (z.re, z.im)).unzip();
    let re = Tensor::<2>::from_data(TensorData::new(re, [rows, cols]), opts::<T>(device));
    let im = Tensor::<2>::from_data(TensorData::new(im, [rows, cols]), opts::<T>(device));

    // $\psi = \operatorname{atan2}(\Im z, \Re z)$, same convention as `Complex::arg`.
    // $\arg 0$ is undefined and GPU `atan2(0, 0)` gives NaN, whereas `Complex::arg` gives $0$:
    // force $\psi = 0$ where $z = 0$ (common in SAR no-data regions).
    let origin = re.clone().equal_elem(0.0).bool_and(im.clone().equal_elem(0.0));
    let psi = im
        .atan2(re)
        .mask_fill(origin, 0.0)
        .into_data()
        .try_into_vec::<T>()
        .expect("phase readback has the wrong dtype");

    Array2::from_shape_vec((rows, cols), psi).unwrap()
}

/// Parallel [`crate::e_pow_phase`]: $e^{j\psi} = \cos\psi + j\sin\psi$ for every pixel,
/// on `device`.
pub fn e_pow_phase<T, S>(arr: &ArrayBase<S, Ix2>, device: &Device) -> Array2<Complex<T>>
where
    T: Float + Element,
    S: Data<Elem = T>,
{
    let (rows, cols) = arr.dim();
    if rows * cols == 0 {
        return Array2::from_shape_vec((rows, cols), Vec::new()).unwrap();
    }

    // Logical (row-major) order, whatever the memory layout of `arr` is.
    let psi: Vec<T> = arr.iter().copied().collect();
    let psi = Tensor::<2>::from_data(TensorData::new(psi, [rows, cols]), opts::<T>(device));

    // $R \times C \times 2$ with last axis $(\cos\psi, \sin\psi)$: one readback.
    let cs = Tensor::stack::<3>(vec![psi.clone().cos(), psi.sin()], 2)
        .into_data()
        .try_into_vec::<T>()
        .expect("e^{j psi} readback has the wrong dtype");

    let z: Vec<Complex<T>> = cs.chunks_exact(2).map(|c| Complex::new(c[0], c[1])).collect();
    Array2::from_shape_vec((rows, cols), z).unwrap()
}

/// Output channels of every Burn `conv2d` are padded to a multiple of this (see [`kernels`]).
const CHANNEL_ALIGN: usize = 4;

/// Normalised 0/1 kernel $K_w / \vert K_w \vert$ of every window visited by `iter`, stacked as
/// `[windows, 1, N, N]` (row $= \Delta y + e$, column $= \Delta x + e$). Accumulated, so a
/// repeated offset counts twice, as in the sequential sum.
///
/// The channel count is padded with all-zero kernels up to a multiple of [`CHANNEL_ALIGN`]:
/// wgpu's `conv2d` takes a much slower path otherwise (2048², $N = 11$: 25 channels 464 ms vs.
/// 28 channels 194 ms; 5 vs. 8: 85 ms vs. 54 ms). The padding channels give $h^2 = 0$ and are
/// never read.
fn kernels<const N: usize>(windows: usize, mut iter: impl FnMut(usize, &mut dyn FnMut(i32, i32)) -> usize) -> Vec<f32> {
    let e = (N / 2) as i32;
    let mut k = vec![0f32; windows.next_multiple_of(CHANNEL_ALIGN) * N * N];
    for w in 0..windows {
        let mut pts: Vec<(i32, i32)> = Vec::new();
        let len = iter(w, &mut |dx, dy| pts.push((dx, dy)));
        let inv = 1.0 / len as f32;
        for (dx, dy) in pts {
            k[(w * N + (dy + e) as usize) * N + (dx + e) as usize] += inv;
        }
    }
    k
}

/// One upload of $z$ as the batch $(\Re z, \Im z)$, `[2, 1, R, C]`, then one `conv2d` with the
/// normalised kernels `k` (`[W, 1, N, N]`) and $\Re^2 + \Im^2$:
///
/// $$h_w^2(j, i) = \Big\vert \frac{1}{\vert K_w \vert} \sum K_w\, e^{j\psi} \Big\vert^2, \qquad
///   [2, 1, R, C] \star [W, 1, N, N] \to [2, W, R', C'] \to [W, R', C'].$$
fn homogeneity2<const N: usize>(x: Tensor<4>, k: Vec<f32>, device: &Device) -> Tensor<3> {
    let [_, _, rows, cols] = x.dims();
    let windows = k.len() / (N * N);
    let (out_r, out_c) = (rows - 2 * (N / 2), cols - 2 * (N / 2));
    let k = Tensor::<4>::from_data(TensorData::new(k, [windows, 1, N, N]), (device, DType::F32));
    let means = conv2d(x, k, None, ConvOptions::new([1, 1], [0, 0], [1, 1], 1));
    means.powi_scalar(2).sum_dim(0).reshape([windows, out_r, out_c])
}

/// Uploads an $e^{j\psi}$ image already computed on the host as the batch
/// $(\Re, \Im)$, `[2, 1, R, C]`, in $f_{32}$.
fn upload_phasor<S: Data<Elem = Complex64>>(z: &ArrayBase<S, Ix2>, device: &Device) -> Tensor<4> {
    let (rows, cols) = z.dim();
    let mut x: Vec<f32> = z.iter().map(|v| v.re as f32).collect();
    x.extend(z.iter().map(|v| v.im as f32));
    Tensor::<4>::from_data(TensorData::new(x, [2, 1, rows, cols]), (device, DType::F32))
}

/// Uploads the **raw** image $z$ once and computes $e^{j\psi}$ **on the device**, as the batch
/// `[2, 1, R, C]`:
///
/// $$e^{j\psi} = \frac{z / a}{\vert z / a \vert}, \quad a = \max(\vert \Re z \vert, \vert \Im z \vert),
///   \qquad e^{j\psi} = 1 \text{ if } z = 0,$$
///
/// the same formula as the native kernel ([`crate::gpu`]): equal to $\cos\psi + j\sin\psi$,
/// $\psi = \arg z$, with no trigonometry, and no overflow / underflow for finite $z$ thanks to
/// the scaling by $a$. The host only converts $z$ to interleaved $f_{32}$ pairs.
pub fn phasor_on_device<T: Float + Send + Sync>(arr: &[Complex<T>], rows: usize, cols: usize, device: &Device) -> Tensor<4> {
    use rayon::prelude::*;
    assert_eq!(arr.len(), rows * cols, "Array dimensions do not match input lenght");
    let f = |v: &T| num_traits::ToPrimitive::to_f32(v).unwrap_or(f32::NAN);
    let pairs: Vec<f32> = arr.par_iter().flat_map_iter(|z| [f(&z.re), f(&z.im)]).collect();
    let z = Tensor::<2>::from_data(TensorData::new(pairs, [rows * cols, 2]), (device, DType::F32));
    let (re, im) = (z.clone().narrow(1, 0, 1), z.narrow(1, 1, 1));
    let a = re.clone().abs().max_pair(im.clone().abs());
    let zero = a.clone().equal_elem(0.0);
    let a = a.mask_fill(zero.clone(), 1.0);
    let (sr, si) = (re / a.clone(), im / a);
    let n = (sr.clone().powi_scalar(2) + si.clone().powi_scalar(2)).sqrt();
    let ur = (sr / n.clone()).mask_fill(zero.clone(), 1.0);
    let ui = (si / n).mask_fill(zero, 0.0);
    Tensor::cat(vec![ur, ui], 1).swap_dims(0, 1).reshape([2, 1, rows, cols])
}

/// Reads a `[1, R', C']` (or `[P, R', C']`) float tensor back as $f_{32}$.
fn read_f32(t: Tensor<3>) -> Vec<f32> {
    t.into_data().try_into_vec::<f32>().expect("f32 readback")
}

/// Reads the `argmax` sector plane back.
fn read_sector(t: Tensor<3, Int>) -> Vec<i64> {
    t.into_data().convert::<i64>().try_into_vec::<i64>().expect("sector readback")
}

/// [`PreMask::narrow_down_all`] on `device` (GPU with feature `gpu`), computed in $f_{32}$.
///
/// At an interior centre every sample is inside the image, so each premask mean is a 2-D
/// cross-correlation with the 0/1 kernel $K_s$ of sector $s$:
///
/// $$\langle e^{j\psi} \rangle_s(j, i) = \frac{1}{\vert K_s \vert}
///   \sum_{\Delta y, \Delta x} K_s(\Delta y + e, \Delta x + e)\, e^{j\psi(j + \Delta y,\ i + \Delta x)}$$
///
/// The 4 sector kernels and $\Omega$ (for [`Narrowed::omni_h2`]) are evaluated as a single
/// `conv2d` ($[2, 1, R, C] \star [5, 1, N, N]$), followed by $\Re^2 + \Im^2$ and an `argmax`
/// over the 4 sectors.
///
/// Results agree with the $f_{64}$ CPU versions up to $f_{32}$ rounding: magnitudes to
/// $\approx 10^{-6}$, and the sector may differ only where two sectors are (numerically) tied.
pub fn narrow_down_burn<const N: usize, const PP: usize, S>(
    pre: &PreMask<N, PP>,
    z: &ArrayBase<S, Ix2>,
    device: &Device,
) -> Array2<Narrowed>
where
    S: Data<Elem = Complex64>,
{
    let (rows, cols) = z.dim();
    let (out_r, out_c) = PreMask::<N, PP>::interior(rows, cols);
    if out_r * out_c == 0 {
        return Array2::default((out_r, out_c));
    }
    // channels: sectors $0..4$, then $\Omega$.
    let k = kernels::<N>(PRE_WINDOWS + 1, |w, f| {
        if w < PRE_WINDOWS { pre.iter_win(w, f); pre.len(w) } else { iter_omni(&mut |x, y| f(x, y)); OMNI_LEN }
    });
    let h2 = homogeneity2::<N>(upload_phasor(z, device), k, device);

    let pre_h2 = h2.clone().narrow(0, 0, PRE_WINDOWS);
    let sector = read_sector(pre_h2.clone().argmax(0));
    let planes = read_f32(Tensor::cat(vec![pre_h2.max_dim(0), h2.narrow(0, PRE_WINDOWS, 1)], 0));
    let (best, omni) = planes.split_at(out_r * out_c);

    let out: Vec<Narrowed> = (0..out_r * out_c)
        .map(|p| {
            let s = sector[p] as usize;
            Narrowed {
                sector: s,
                window: pre.sector_center_window(s),
                magnitude: (best[p] as f64).sqrt(),
                omni_h2: omni[p] as f64,
            }
        })
        .collect();
    Array2::from_shape_vec((out_r, out_c), out).unwrap()
}

/// $h_\Omega > h_q$ decision shared by the burn selections (same rule as the CPU kernel).
#[inline]
fn decide(n: Narrowed, hq2: f32, omni: usize) -> Selected {
    let hq2 = hq2 as f64;
    let (window, h2) = if n.omni_h2 > hq2 { (omni, n.omni_h2) } else { (n.window, hq2) };
    Selected { coarse: n, window, magnitude: h2.sqrt() }
}

/// [`MaskList::select_all`] on `device` (GPU with feature `gpu`), computed in $f_{32}$, for an
/// existing coarse map (e.g. after the IDW refinement changed `window`).
///
/// The directional window $q$ differs per centre, so all $m$ strip means are evaluated as one
/// `conv2d` with the normalised kernels $K_q / \vert K_q \vert$
/// ($[2, 1, R, C] \star [m, 1, N, N] \to h^2 \in [m, R', C']$), then $h_q^2$ is picked per centre
/// with a `gather` on the window index from `coarse`. $h_\Omega^2$ comes from
/// [`Narrowed::omni_h2`]. Only the $h_q^2$ plane is read back.
///
/// Prefer [`narrow_select_burn`] when the coarse map does not need to be modified in between:
/// it uploads $z$ once instead of twice.
///
/// # Panics
///
/// If `coarse` is not the interior map of `z`, or holds a window $\ge m$.
pub fn select_burn<const N: usize, const PP: usize, S>(
    mask: &MaskList<N, PP>,
    z: &ArrayBase<S, Ix2>,
    coarse: &Array2<Narrowed>,
    device: &Device,
) -> Array2<Selected>
where
    S: Data<Elem = Complex64>,
{
    let (rows, cols) = z.dim();
    let (out_r, out_c) = PreMask::<N, PP>::interior(rows, cols);
    assert_eq!(coarse.dim(), (out_r, out_c), "coarse map is not the interior of z");
    if out_r * out_c == 0 {
        return Array2::default((out_r, out_c));
    }
    let m = mask.num_windows();
    assert!(coarse.iter().all(|n| n.window < m), "coarse map holds an out-of-range window");

    let k = kernels::<N>(m, |q, f| { mask.iter_win(q, f); mask.len(q) });
    let h2 = homogeneity2::<N>(upload_phasor(z, device), k, device);

    let idx: Vec<i64> = coarse.iter().map(|n| n.window as i64).collect();
    let idx = Tensor::<3, Int>::from_data(TensorData::new(idx, [1, out_r, out_c]), device);
    let hq = read_f32(h2.gather(0, idx));

    let out: Vec<Selected> = coarse.iter().zip(hq).map(|(n, hq)| decide(*n, hq, mask.omni())).collect();
    Array2::from_shape_vec((out_r, out_c), out).unwrap()
}

/// Fused [`narrow_down_burn`] + [`select_burn`]: the whole window selection with **one**
/// upload of $z$, **one** `conv2d` and **one** float readback, so host $\leftrightarrow$ device
/// traffic is about half that of calling the two stages.
///
/// Channels of the convolution ($W = 4 + m + 1$, i.e. 25 for $N = 11$):
///
/// | channels | windows |
/// |---|---|
/// | $0..4$ | premask sectors $s$ |
/// | $4..4 + m$ | strips $S_1(\theta_q)$ |
/// | $4 + m$ | $\Omega$ |
///
/// On the device: $\hat s = \arg\max_s h_s^2$, its initial window
/// $q_0 = \hat s \cdot \frac{m}{4} + \lfloor \frac{m/4 + 1}{2} \rfloor$
/// ([`PreMask::sector_center_window`]; no wrap-around since $q_0 < m$ for $N \ge 5$), and
/// $h_{q_0}^2$ gathered from channel $4 + q_0$. Read back: $\hat s$ and the planes
/// $(\max_s h_s^2,\ h_{q_0}^2,\ h_\Omega^2)$ in one tensor.
///
/// Same results as [`narrow_down_burn`] then [`select_burn`] (both $f_{32}$).
pub fn narrow_select_burn<const N: usize, const PP: usize, S>(
    mask: &MaskList<N, PP>,
    z: &ArrayBase<S, Ix2>,
    device: &Device,
) -> Array2<Selected>
where
    S: Data<Elem = Complex64>,
{
    let (rows, cols) = z.dim();
    narrow_select_core(mask, rows, cols, || upload_phasor(z, device), device)
}

/// [`narrow_select_burn`] on the **raw** image $z$: $e^{j\psi}$ is computed on the device by
/// [`phasor_on_device`], so the host only converts and uploads $z$. Used by
/// [`crate::sar_filter_burn`].
pub fn narrow_select_burn_raw<T: Float + Send + Sync, const N: usize, const PP: usize>(
    mask: &MaskList<N, PP>,
    arr: &[Complex<T>],
    rows: usize,
    cols: usize,
    device: &Device,
) -> Array2<Selected> {
    assert_eq!(arr.len(), rows * cols, "Array dimensions do not match input lenght");
    narrow_select_core(mask, rows, cols, || phasor_on_device(arr, rows, cols, device), device)
}

/// Shared body of the fused selection; `x` yields the `[2, 1, R, C]` phasor batch (only
/// called for a non-empty interior).
fn narrow_select_core<const N: usize, const PP: usize>(
    mask: &MaskList<N, PP>,
    rows: usize,
    cols: usize,
    x: impl FnOnce() -> Tensor<4>,
    device: &Device,
) -> Array2<Selected> {
    let (out_r, out_c) = PreMask::<N, PP>::interior(rows, cols);
    if out_r * out_c == 0 {
        return Array2::default((out_r, out_c));
    }
    let (pre, m, np) = (&mask.pre, mask.num_windows(), out_r * out_c);
    let (wps, c0) = (pre.windows_per_sector(), pre.sector_center_window(0));
    assert!(3 * wps + c0 < m, "sector centre window must not wrap (N >= 5)");

    let k = kernels::<N>(PRE_WINDOWS + m + 1, |w, f| match w {
        w if w < PRE_WINDOWS => { pre.iter_win(w, f); pre.len(w) }
        w => { mask.iter_win(w - PRE_WINDOWS, f); mask.len(w - PRE_WINDOWS) } // $q = m$ is $\Omega$
    });
    let h2 = homogeneity2::<N>(x(), k, device);

    let pre_h2 = h2.clone().narrow(0, 0, PRE_WINDOWS);
    let sector = pre_h2.clone().argmax(0); // [1, R', C']
    // channel of $q_0$: $4 + \hat s \cdot m/4 + c_0$
    let idx = sector.clone().mul_scalar(wps as i64).add_scalar((PRE_WINDOWS + c0) as i64);
    // One readback: the graph is lazy, and every separate readback would re-run the convolution.
    let planes = read_f32(Tensor::cat(
        vec![sector.float(), pre_h2.max_dim(0), h2.clone().gather(0, idx), h2.narrow(0, PRE_WINDOWS + m, 1)],
        0,
    ));
    let (sector, planes) = planes.split_at(np);
    let (best, rest) = planes.split_at(np);
    let (hq, omni) = rest.split_at(np);

    let out: Vec<Selected> = (0..np)
        .map(|p| {
            let s = sector[p] as usize; // exact: small integers in $f_{32}$
            let n = Narrowed {
                sector: s,
                window: pre.sector_center_window(s),
                magnitude: (best[p] as f64).sqrt(),
                omni_h2: omni[p] as f64,
            };
            decide(n, hq[p], mask.omni())
        })
        .collect();
    Array2::from_shape_vec((out_r, out_c), out).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::f64::consts::PI;
    use ndarray::s;

    /// $x \mapsto f_{64}$ (`to_f64` is ambiguous between num-traits and Burn's `ToElement`).
    fn f<T: Float>(x: T) -> f64 {
        num_traits::ToPrimitive::to_f64(&x).unwrap()
    }

    /// Deterministic pseudo-random sequence in $[-1, 1)$ (LCG, no extra dependency).
    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    /// Image of shape $(R, C)$ with random samples plus the special cases of $\operatorname{atan2}$:
    /// axes, quadrant diagonals, the origin and the branch cut $\psi \approx \pm\pi$.
    fn image<T: Float>(rows: usize, cols: usize) -> Vec<Complex<T>> {
        let special = [
            (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0),
            (1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0),
            (0.0, 0.0), (-1.0, 1e-7), (-1.0, -1e-7), (1e3, -1e-3),
        ];
        let mut seed = 42;
        (0..rows * cols)
            .map(|k| {
                let (re, im) = special
                    .get(k)
                    .copied()
                    .unwrap_or_else(|| (100.0 * lcg(&mut seed), 100.0 * lcg(&mut seed)));
                Complex::new(T::from(re).unwrap(), T::from(im).unwrap())
            })
            .collect()
    }

    /// Angular distance $\vert e^{ja} - e^{jb} \vert$: insensitive to the $\pm\pi$ branch cut,
    /// where $\operatorname{atan2}$ implementations may legitimately disagree on the sign.
    fn angle_dist(a: f64, b: f64) -> f64 {
        (Complex::new(0.0, a).exp() - Complex::new(0.0, b).exp()).norm()
    }

    fn check_gen_phase<T: Float + Element>(device: &Device, tol: f64) {
        for (rows, cols) in [(1, 1), (7, 13), (64, 33)] {
            let z = image::<T>(rows, cols);
            let seq = crate::interferogram::gen_phase(&z, rows, cols);
            let par = gen_phase(&z, rows, cols, device);
            assert_eq!(seq.dim(), par.dim());
            for (idx, (a, b)) in seq.indexed_iter().zip(par.iter()).map(|((i, a), b)| (i, (a, b))) {
                let (a, b) = (f(*a), f(*b));
                assert!(b.abs() <= PI + tol, "psi out of range at {idx:?}: {b}");
                assert!(angle_dist(a, b) <= tol, "gen_phase mismatch at {idx:?}: seq {a} par {b}");
            }
        }
    }

    fn check_e_pow_phase<T: Float + Element>(device: &Device, tol: f64) {
        for (rows, cols) in [(1, 1), (7, 13), (64, 33)] {
            let mut seed = 7;
            let psi = Array2::from_shape_fn((rows, cols), |_| T::from(PI * lcg(&mut seed)).unwrap());
            let seq = crate::e_pow_phase(&psi);
            let par = e_pow_phase(&psi, device);
            assert_eq!(seq.dim(), par.dim());
            for ((idx, a), b) in seq.indexed_iter().zip(par.iter()) {
                let d = Complex::new(f(a.re - b.re), f(a.im - b.im));
                assert!(d.norm() <= tol, "e_pow_phase mismatch at {idx:?}: seq {a} par {b}");
                // $\vert e^{j\psi} \vert = 1$
                assert!((f(b.norm()) - 1.0).abs() <= tol);
            }

            // Non-contiguous view: a column-strided slice must give the same result.
            let view = psi.slice(s![.., ..;2]);
            let seq = crate::e_pow_phase(&view);
            let par = e_pow_phase(&view, device);
            for (a, b) in seq.iter().zip(par.iter()) {
                assert!(f((*a - *b).norm()) <= tol);
            }
        }
    }

    #[test]
    fn gen_phase_cpu_f32() { check_gen_phase::<f32>(&Device::flex(), 1e-5); }

    #[test]
    fn gen_phase_cpu_f64() { check_gen_phase::<f64>(&Device::flex(), 1e-12); }

    #[test]
    fn e_pow_phase_cpu_f32() { check_e_pow_phase::<f32>(&Device::flex(), 1e-5); }

    #[test]
    fn e_pow_phase_cpu_f64() { check_e_pow_phase::<f64>(&Device::flex(), 1e-12); }

    /// Round trip $\psi \to e^{j\psi} \to \psi$ entirely on the device.
    #[test]
    fn round_trip_cpu() {
        let d = Device::flex();
        let (rows, cols) = (16, 9);
        let z = image::<f64>(rows, cols);
        let psi = gen_phase(&z, rows, cols, &d);
        let back = gen_phase(e_pow_phase(&psi, &d).as_slice().unwrap(), rows, cols, &d);
        for (a, b) in psi.iter().zip(back.iter()) {
            assert!(angle_dist(*a, *b) <= 1e-12);
        }
    }

    #[test]
    fn empty_input() {
        let d = Device::flex();
        assert_eq!(gen_phase::<f32>(&[], 0, 5, &d).dim(), (0, 5));
        assert_eq!(e_pow_phase(&Array2::<f32>::zeros((3, 0)), &d).dim(), (3, 0));
    }

    #[test]
    #[should_panic(expected = "Array dimensions do not match")]
    fn gen_phase_shape_mismatch() {
        gen_phase(&image::<f32>(2, 2), 3, 3, &Device::flex());
    }

    /// `narrow_down_burn` vs the sequential `narrow_down_all`: magnitudes within $f_{32}$
    /// rounding, sectors equal except on numerical ties.
    fn check_narrow_down(device: &Device) {
        use crate::model::vieira::WINDOW11X11;
        let pre = &WINDOW11X11.pre;
        for (rows, cols) in [(11, 11), (40, 57), (5, 30)] {
            let mut seed = 3;
            let z = Array2::from_shape_fn((rows, cols), |(y, x)| {
                let (x, y) = (x as f64, y as f64);
                Complex64::from_polar(1.0, 0.8 * x - 0.3 * y + 0.4 * lcg(&mut seed))
            });
            let seq = pre.narrow_down_all(&z);
            let gpu = narrow_down_burn(pre, &z, device);
            assert_eq!(seq.dim(), gpu.dim());
            let mut differ = 0;
            for ((idx, a), b) in seq.indexed_iter().zip(gpu.iter()) {
                assert!((a.magnitude - b.magnitude).abs() < 1e-5, "{idx:?}: {a:?} vs {b:?}");
                if a.sector != b.sector { differ += 1; }
                else { assert_eq!(a.window, b.window); }
            }
            assert!(differ * 100 <= seq.len(), "{differ} sector mismatches of {}", seq.len());
        }
    }

    #[test]
    fn narrow_down_burn_cpu() { check_narrow_down(&Device::flex()); }

    /// `select_burn` vs the sequential `select_all` on the same coarse map: magnitudes within
    /// $f_{32}$ rounding, windows equal except where $h_q \approx h_\Omega$.
    fn check_select(device: &Device) {
        use crate::model::vieira::WINDOW11X11;
        let m = &*WINDOW11X11;
        for (rows, cols) in [(11, 11), (40, 57), (5, 30)] {
            let mut seed = 5;
            let z = Array2::from_shape_fn((rows, cols), |(y, x)| {
                let (x, y) = (x as f64, y as f64);
                Complex64::from_polar(1.0, 0.6 * x - 0.3 * y + 0.8 * lcg(&mut seed))
            });
            let coarse = m.pre.narrow_down_all(&z);
            let seq = m.select_all(&z, &coarse);
            let gpu = select_burn(m, &z, &coarse, device);
            assert_eq!(seq.dim(), gpu.dim());
            let mut differ = 0;
            for ((idx, a), b) in seq.indexed_iter().zip(gpu.iter()) {
                assert_eq!(a.coarse, b.coarse);
                if a.window != b.window { differ += 1; continue; }
                assert!((a.magnitude - b.magnitude).abs() < 1e-5, "{idx:?}: {a:?} vs {b:?}");
            }
            assert!(differ * 100 <= seq.len(), "{differ} window mismatches of {}", seq.len());
        }
    }

    #[test]
    fn select_burn_cpu() { check_select(&Device::flex()); }

    /// The fused path equals the two-stage path (both $f_{32}$) and the $f_{64}$ CPU path up to
    /// rounding / near-ties.
    fn check_fused(device: &Device) {
        use crate::model::vieira::{WINDOW11X11, WINDOW9X9};
        fn one<const N: usize, const PP: usize>(m: &MaskList<N, PP>, device: &Device) {
            for (rows, cols) in [(11, 11), (40, 57), (5, 30), (64, 64)] {
                let mut seed = 9;
                let z = Array2::from_shape_fn((rows, cols), |(y, x)| {
                    let (x, y) = (x as f64, y as f64);
                    Complex64::from_polar(1.0, 0.5 * x - 0.2 * y + 0.9 * lcg(&mut seed))
                });
                let fused = narrow_select_burn(m, &z, device);
                let coarse = narrow_down_burn(&m.pre, &z, device);
                let staged = select_burn(m, &z, &coarse, device);
                assert_eq!(fused.dim(), staged.dim());
                for (a, b) in fused.iter().zip(staged.iter()) {
                    assert_eq!(a.coarse.sector, b.coarse.sector);
                    assert_eq!(a.window, b.window);
                    assert!((a.magnitude - b.magnitude).abs() < 1e-6);
                    assert!((a.coarse.omni_h2 - b.coarse.omni_h2).abs() < 1e-6);
                }
                let cpu = m.select_all(&z, &m.pre.narrow_down_all(&z));
                let same = cpu.iter().zip(fused.iter()).filter(|(a, b)| a.window == b.window).count();
                assert!(same * 100 >= 98 * cpu.len(), "{same} of {}", cpu.len());
                for (a, b) in cpu.iter().zip(fused.iter()).filter(|(a, b)| a.window == b.window) {
                    assert!((a.magnitude - b.magnitude).abs() < 1e-5);
                    assert!((a.coarse.omni_h2 - b.coarse.omni_h2).abs() < 1e-5);
                }
            }
        }
        one(&*WINDOW11X11, device);
        one(&*WINDOW9X9, device);
    }

    #[test]
    fn narrow_select_burn_cpu() { check_fused(&Device::flex()); }

    /// `phasor_on_device` equals the CPU's $\cos\psi + j\sin\psi$, $\psi = \arg z$, to $f_{32}$
    /// rounding, has $\vert e^{j\psi} \vert = 1$, maps $z = 0 \mapsto 1$ and survives
    /// $\vert z \vert \in \{10^{-30}, 10^{30}\}$ (where an unscaled $\vert z \vert^2$ would
    /// underflow / overflow in $f_{32}$).
    fn check_phasor(device: &Device) {
        let (rows, cols) = (9, 13);
        let mut z = image::<f32>(rows, cols);
        z[20] = Complex::new(1e-30, -1e-30);
        z[21] = Complex::new(-1e30, 3e30);
        let x = phasor_on_device(&z, rows, cols, device).into_data().try_into_vec::<f32>().unwrap();
        let (re, im) = x.split_at(rows * cols);
        for (k, v) in z.iter().enumerate() {
            let want = if v.re == 0.0 && v.im == 0.0 { (1.0, 0.0) } else {
                let p = f(v.arg()); (p.cos(), p.sin())
            };
            let got = (re[k] as f64, im[k] as f64);
            assert!((got.0 - want.0).abs() < 1e-6 && (got.1 - want.1).abs() < 1e-6, "{k}: {v} -> {got:?}, want {want:?}");
            assert!(((got.0 * got.0 + got.1 * got.1).sqrt() - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn phasor_on_device_cpu() { check_phasor(&Device::flex()); }

    #[cfg(feature = "gpu")]
    mod gpu {
        use super::*;
        use burn::tensor::DeviceKind;

        fn gpu() -> Device { Device::wgpu(DeviceKind::DefaultDevice) }

        #[test]
        fn gen_phase_gpu_f32() { check_gen_phase::<f32>(&gpu(), 1e-5); }

        #[test]
        fn e_pow_phase_gpu_f32() { check_e_pow_phase::<f32>(&gpu(), 1e-5); }

        #[test]
        fn narrow_down_burn_gpu() { check_narrow_down(&gpu()); }

        #[test]
        fn select_burn_gpu() { check_select(&gpu()); }

        #[test]
        fn narrow_select_burn_gpu() { check_fused(&gpu()); }

        #[test]
        fn phasor_on_device_gpu() { check_phasor(&gpu()); }
    }
}
