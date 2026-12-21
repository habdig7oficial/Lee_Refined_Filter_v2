//! Data-parallel versions of [`crate::interferogram::gen_phase`] and [`crate::e_pow_phase`]
//! built on [Burn](https://burn.dev) (feature `burn`, GPU with feature `gpu`).
//!
//! Both maps are purely element-wise, so every pixel $(k\_x, k\_y)$ is independent:
//!
//! $$\psi(k\_x, k\_y) = \operatorname{atan2}\big(\Im z(k\_x, k\_y),\ \Re z(k\_x, k\_y)\big) \in (-\pi, \pi]$$
//!
//! $$e^{j\psi(k\_x, k\_y)} = \cos\psi(k\_x, k\_y) + j \sin\psi(k\_x, k\_y)$$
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
//! The computation runs in the dtype of `T` ($f\_{32}$ or $f\_{64}$). Most GPUs (Metal included)
//! have no $f\_{64}$ support, so use `T = f32` there. GPU transcendental functions are
//! approximations: expect an absolute error of order $10^{-6}$ against the sequential
//! version for $f\_{32}$, not bit-exact results.

use burn::tensor::{module::{conv2d, max_pool2d}, ops::{ConvOptions, MaxPoolOptions, PadMode}, DType, Element, Int, Tensor, TensorData};
use ndarray::{Array2, ArrayBase, Data, Ix2};
use num_complex::{Complex, Complex64};

use crate::model::coarse::Narrowed;
use crate::model::refine::IDW_THRESHOLD;
use crate::model::select::Selected;
use crate::model::vieira::PRE_WINDOWS;
use crate::model::windows::{IdwAngle, WindowSet};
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

/// Normalised 0/1 kernel $K\_w / \vert K\_w \vert$ of every window visited by `iter`, stacked as
/// `[windows, 1, N, N]` (row $= \Delta y + e$, column $= \Delta x + e$). Accumulated, so a
/// repeated offset counts twice, as in the sequential sum.
///
/// The channel count is padded with all-zero kernels up to a multiple of [`CHANNEL_ALIGN`]:
/// wgpu's `conv2d` takes a much slower path otherwise (2048², $N = 11$: 25 channels 464 ms vs.
/// 28 channels 194 ms; 5 vs. 8: 85 ms vs. 54 ms). The padding channels give $h^2 = 0$ and are
/// never read.
fn kernels(n: usize, windows: usize, mut iter: impl FnMut(usize, &mut dyn FnMut(i32, i32)) -> usize) -> Vec<f32> {
    #[allow(non_snake_case)]
    let N = n;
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
/// $$h\_w^2(j, i) = \Big\vert \frac{1}{\vert K\_w \vert} \sum K\_w\\, e^{j\psi} \Big\vert^2, \qquad
///   [2, 1, R, C] \star [W, 1, N, N] \to [2, W, R', C'] \to [W, R', C'].$$
fn homogeneity2(n: usize, x: Tensor<4>, k: Vec<f32>, device: &Device) -> Tensor<3> {
    #[allow(non_snake_case)]
    let N = n;
    let [_, _, rows, cols] = x.dims();
    let windows = k.len() / (N * N);
    let (out_r, out_c) = (rows - 2 * (N / 2), cols - 2 * (N / 2));
    let k = Tensor::<4>::from_data(TensorData::new(k, [windows, 1, N, N]), (device, DType::F32));
    let means = conv2d(x, k, None, ConvOptions::new([1, 1], [0, 0], [1, 1], 1));
    means.powi_scalar(2).sum_dim(0).reshape([windows, out_r, out_c])
}

/// Uploads an $e^{j\psi}$ image already computed on the host as the batch
/// $(\Re, \Im)$, `[2, 1, R, C]`, in $f\_{32}$.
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
/// the scaling by $a$. The host only converts $z$ to interleaved $f\_{32}$ pairs.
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

/// Reads a `[1, R', C']` (or `[P, R', C']`) float tensor back as $f\_{32}$.
fn read_f32(t: Tensor<3>) -> Vec<f32> {
    t.into_data().try_into_vec::<f32>().expect("f32 readback")
}

/// Reads the `argmax` sector plane back.
fn read_sector(t: Tensor<3, Int>) -> Vec<i64> {
    t.into_data().convert::<i64>().try_into_vec::<i64>().expect("sector readback")
}

/// Normalised kernels of the coarse step: the 4 preprocessing windows, then $\Omega$.
fn coarse_kernels<W: WindowSet>(w: &W) -> Vec<f32> {
    kernels(W::SIDE, PRE_WINDOWS + 1, |k, f| {
        if k < PRE_WINDOWS { w.pre_iter(k, f); w.pre_len(k) } else { w.iter_win(w.omni(), f); w.len(w.omni()) }
    })
}

/// [`coarse::narrow_down_all`](crate::model::coarse::narrow_down_all) on `device` (GPU with feature `gpu`), computed in $f\_{32}$.
///
/// At an interior centre every sample is inside the image, so each premask mean is a 2-D
/// cross-correlation with the 0/1 kernel $K\_s$ of sector $s$:
///
/// $$\langle e^{j\psi} \rangle\_s(j, i) = \frac{1}{\vert K\_s \vert}
///   \sum\_{\Delta y, \Delta x} K\_s(\Delta y + e, \Delta x + e)\\, e^{j\psi(j + \Delta y,\ i + \Delta x)}$$
///
/// The 4 sector kernels and $\Omega$ (for [`Narrowed::omni_h2`]) are evaluated as a single
/// `conv2d` ($[2, 1, R, C] \star [5, 1, N, N]$), followed by $\Re^2 + \Im^2$ and an `argmax`
/// over the 4 sectors.
///
/// Results agree with the $f\_{64}$ CPU versions up to $f\_{32}$ rounding: magnitudes to
/// $\approx 10^{-6}$, and the sector may differ only where two sectors are (numerically) tied.
pub fn narrow_down_burn<W: WindowSet, S>(
    pre: &W,
    z: &ArrayBase<S, Ix2>,
    device: &Device,
) -> Array2<Narrowed>
where
    S: Data<Elem = Complex64>,
{
    let (rows, cols) = z.dim();
    let (out_r, out_c) = W::interior(rows, cols);
    if out_r * out_c == 0 {
        return Array2::default((out_r, out_c));
    }
    // channels: sectors $0..4$, then $\Omega$.
    let k = coarse_kernels(pre);
    let h2 = homogeneity2(W::SIDE, upload_phasor(z, device), k, device);

    let pre_h2 = h2.clone().narrow(0, 0, PRE_WINDOWS);
    let sector = read_sector(pre_h2.clone().argmax(0));
    let planes = read_f32(Tensor::cat(vec![pre_h2.max_dim(0), h2.narrow(0, PRE_WINDOWS, 1)], 0));
    let (best, omni) = planes.split_at(out_r * out_c);

    let out: Vec<Narrowed> = (0..out_r * out_c)
        .map(|p| {
            let s = sector[p] as usize;
            Narrowed {
                sector: s,
                window: pre.pre_window(s),
                magnitude: (best[p] as f64).sqrt(),
                omni_h2: omni[p] as f64,
            }
        })
        .collect();
    Array2::from_shape_vec((out_r, out_c), out).unwrap()
}

/// The whole [`crate::sar_filter`] on a Burn `device`, every stage on the device, with **one**
/// upload of $z$ and **one** final readback ($f\_{32}$):
///
/// 1. **Phasor:** [`phasor_on_device`], the `[2, 1, R, C]` batch shared by every stage.
/// 2. **Coarse:** one `conv2d` with the 4 sector kernels and $\Omega$ (padded to 8 channels, see
///    [`kernels`]), then $h\_s^2 = \Re^2 + \Im^2$, $\hat s = \arg\max\_s h\_s^2$,
///    $h = \sqrt{\max\_s h\_s^2}$ and $h\_\Omega^2$, all kept as tensors.
/// 3. **IDW** ([`refine`](crate::model::refine), doubled angle or literal eq. 9 as
///    [`WindowSet::idw_angle`] says), on whole-map tensors:
///    * $\mathrm{Max}\_c$ by `max_pool2d` ($N \times N$, stride 1, padding $e$);
///    * the $h$ and $\hat s$ maps are zero-padded by $e$, and the 4 maps $h\_k [\hat s\_k = s]$ are
///      made once. For each of the $N^2 - 1$ offsets (the centre has $c\_{cc} = 0$) a shifted
///      slice gives every centre's neighbour at once, and
///      $W\_s \mathrel{+}= c\_{ck}\\,[h\_k > 0.3\\,\mathrm{Max}\_c]\\, h\_k [\hat s\_k = s]$;
///    * zero padding implements the valid-neighbours rule: magnitudes are $\ge 0$, so a padded
///      $0$ neither raises $\mathrm{Max}\_c$ nor votes ($0 > 0.3\\,\mathrm{Max}\_c$ is false);
///    * (an earlier version gathered the neighbourhoods with `unfold4d`, which Burn implements as
///      a dense convolution with $N^2$ one-hot output channels: 3.74 s instead of the shifted
///      slices' time at 2048², see `optimizations.md`);
///    * $E = \sum\_s W\_s e^{jk\gamma\_s}$, $\hat\gamma = \frac1k \operatorname{atan2}$, $q^\* =
///      \lfloor \hat\gamma m / \pi + \frac12 \rfloor \bmod m$ (doubled, $k = 2$) or clamped to
///      $m - 1$ (literal, $k = 1$), or $q\_0$ where $E = 0$; $q\_0$ comes from a 4-entry table of
///      [`WindowSet::pre_window`].
/// 4. **Selection:** one `conv2d` with the $m$ strips (padded to a multiple of 4), $h\_{q^\*}^2$ by
///    `gather`, then $\Omega$ where $h\_\Omega^2 > h\_{q^\*}^2$.
/// 5. **Readback:** the 7 output planes in one tensor.
///
/// Values agree with the $f\_{64}$ CPU path to $\approx 10^{-6}$; a decision (sector, $q^\*$,
/// $\Omega$) can differ only at a numerical near-tie. Burn's `atan2` is approximate in $f\_{32}$.
pub fn sar_filter_burn_core<T: Float + Send + Sync, W: WindowSet>(
    mask: &W,
    arr: &[Complex<T>],
    rows: usize,
    cols: usize,
    device: &Device,
) -> Array2<Selected> {
    assert_eq!(arr.len(), rows * cols, "Array dimensions do not match input lenght");
    let (out_r, out_c) = W::interior(rows, cols);
    if out_r * out_c == 0 {
        return Array2::default((out_r, out_c));
    }
    #[allow(non_snake_case)]
    let N = W::SIDE;
    let (m, e, np) = (mask.num_windows(), N / 2, out_r * out_c);
    let mode = mask.idw_angle();
    let e2 = mask.sector_phasors(mode);

    // 1. phasor, once
    let x = phasor_on_device(arr, rows, cols, device);

    // 2. coarse: channels 0..4 sectors, 4 = Omega
    let h2 = homogeneity2(N, x.clone(), coarse_kernels(mask), device);
    let pre_h2 = h2.clone().narrow(0, 0, PRE_WINDOWS);
    let sector = pre_h2.clone().argmax(0).reshape([out_r, out_c]); // Int
    let mag = pre_h2.max_dim(0).sqrt().reshape([out_r, out_c]);
    let omni_h2 = h2.narrow(0, PRE_WINDOWS, 1).reshape([out_r, out_c]);
    // $q_0 = $ `pre_window(sector)`, a 4-entry table
    let mut q0 = sector.zeros_like();
    for s in 0..PRE_WINDOWS {
        q0 = q0.mask_fill(sector.clone().equal_elem(s as i64), mask.pre_window(s) as i64);
    }

    // 3. IDW over shifted slices of the zero-padded maps (valid-neighbours rule, see below)
    let hp = mag.clone().pad([(e, e), (e, e)], PadMode::Constant(0.0));
    let sp = sector.clone().float().pad([(e, e), (e, e)], PadMode::Constant(0.0));
    // $h_k [s_k = s]$ for the 4 sectors, padded: one masked copy per sector, made once
    let hs: Vec<Tensor<2>> = (0..PRE_WINDOWS)
        .map(|s| hp.clone().mask_where(sp.clone().not_equal_elem(s as f32), hp.zeros_like()))
        .collect();
    let mx = max_pool2d(
        mag.clone().reshape([1, 1, out_r, out_c]),
        MaxPoolOptions { kernel_size: [N, N], stride: [1, 1], padding: [(e, e), (e, e)], dilation: [1, 1], ceil_mode: false },
    )
    .reshape([out_r, out_c]);
    let thr = mx.mul_scalar(IDW_THRESHOLD as f32);
    let zeros = Tensor::<2>::zeros([out_r, out_c], (device, DType::F32));
    let mut ws: Vec<Tensor<2>> = vec![zeros.clone(); PRE_WINDOWS];
    let shift = |t: &Tensor<2>, dy: usize, dx: usize| t.clone().narrow(0, dy, out_r).narrow(1, dx, out_c);
    for dy in 0..N {
        for dx in 0..N {
            let c = mask.idw(dx as i32 - e as i32, dy as i32 - e as i32) as f32;
            if c == 0.0 {
                continue; // the centre: $T_{idw}[0] = 0$
            }
            // $c_{ck}\,[h_k > 0.3\,\mathrm{Max}_c]$, then $W_s \mathrel{+}= c_{ck}\,[\cdot]\, h_k [s_k = s]$
            let vote = zeros.clone().add_scalar(c).mask_where(shift(&hp, dy, dx).lower_equal(thr.clone()), zeros.clone());
            for (w, h) in ws.iter_mut().zip(&hs) {
                *w = w.clone() + shift(h, dy, dx) * vote.clone();
            }
        }
    }
    let (mut re, mut im) = (zeros.clone(), zeros.clone());
    for (w, p) in ws.into_iter().zip(e2.iter()) {
        re = re + w.clone().mul_scalar(p.re as f32);
        im = im + w.mul_scalar(p.im as f32);
    }
    let none = re.clone().equal_elem(0.0).bool_and(im.clone().equal_elem(0.0));
    let g = im.atan2(re).mul_scalar((1.0 / mode.factor()) as f32);
    let g = g.clone().mask_where(g.clone().lower_elem(0.0), g.add_scalar(core::f64::consts::PI as f32));
    let t = g.mul_scalar(m as f32 / core::f64::consts::PI as f32).add_scalar(0.5).floor().int();
    // `refine::window_of`: doubled wraps mod m, literal takes the closest window without wrap
    let q = match mode {
        IdwAngle::Doubled => t.remainder_scalar(m as i64),
        IdwAngle::Literal => t.clamp_max(m as i64 - 1),
    };
    let q = q.mask_where(none, q0.clone()); // [R', C'] Int; no vote keeps $q_0$

    // 4. selection on the same phasor batch
    let k = kernels(N, m, |w, f| { mask.iter_win(w, f); mask.len(w) });
    let hq2 = homogeneity2(N, x, k, device).gather(0, q.clone().reshape([1, out_r, out_c])).reshape([out_r, out_c]);
    let use_omni = omni_h2.clone().greater(hq2.clone());
    let sel = q.clone().mask_fill(use_omni.clone(), m as i64);
    let sel_mag = hq2.mask_where(use_omni, omni_h2.clone()).sqrt();

    // 5. one readback: sector, q0, h, h_Omega^2, q*, window, magnitude
    let planes = Tensor::cat(
        vec![sector.float(), q0.float(), mag, omni_h2, q.float(), sel.float(), sel_mag],
        0,
    )
    .into_data()
    .try_into_vec::<f32>()
    .expect("f32 readback");
    let p = |k: usize, i: usize| planes[k * np + i];
    let out: Vec<Selected> = (0..np)
        .map(|i| Selected {
            coarse: Narrowed { sector: p(0, i) as usize, window: p(1, i) as usize, magnitude: p(2, i) as f64, omni_h2: p(3, i) as f64 },
            refined: p(4, i) as usize,
            window: p(5, i) as usize,
            magnitude: p(6, i) as f64,
        })
        .collect();
    Array2::from_shape_vec((out_r, out_c), out).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::f64::consts::PI;
    use ndarray::s;

    /// $x \mapsto f\_{64}$ (`to_f64` is ambiguous between num-traits and Burn's `ToElement`).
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

    /// `narrow_down_burn` vs the sequential `narrow_down_all`: magnitudes within $f\_{32}$
    /// rounding, sectors equal except on numerical ties.
    fn check_narrow_down(device: &Device) {
        use crate::model::vieira::WINDOW11X11;
        let w = &*WINDOW11X11;
        for (rows, cols) in [(11, 11), (40, 57), (5, 30)] {
            let mut seed = 3;
            let z = Array2::from_shape_fn((rows, cols), |(y, x)| {
                let (x, y) = (x as f64, y as f64);
                Complex64::from_polar(1.0, 0.8 * x - 0.3 * y + 0.4 * lcg(&mut seed))
            });
            let seq = w.pre.narrow_down_all(&z);
            let gpu = narrow_down_burn(w, &z, device);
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

    /// `sar_filter_burn_core` vs the $f\_{64}$ CPU pipeline: values within rounding, decisions
    /// equal except at justified near-ties (see `testutil::assert_matches_cpu`).
    fn check_pipeline(device: &Device) {
        use crate::model::vieira::{WINDOW11X11, WINDOW9X9};
        for (rows, cols, seed) in [(40, 57, 3u64), (11, 11, 4), (5, 30, 5), (70, 64, 6)] {
            let z = crate::testutil::noisy_fringes(rows, cols, seed);
            let got = sar_filter_burn_core(&*WINDOW11X11, &z, rows, cols, device);
            crate::testutil::assert_matches_cpu(&*WINDOW11X11, &z, rows, cols, &got, 1e-5);
            let got = sar_filter_burn_core(&*WINDOW9X9, &z, rows, cols, device);
            crate::testutil::assert_matches_cpu(&*WINDOW9X9, &z, rows, cols, &got, 1e-5);
            // the paper's windows, literal IDW and doubled
            use crate::model::{lee::LEE2020, windows::{IdwAngle, WithIdw}};
            let got = sar_filter_burn_core(&LEE2020, &z, rows, cols, device);
            crate::testutil::assert_matches_cpu(&LEE2020, &z, rows, cols, &got, 1e-5);
            let dbl = WithIdw::new(&LEE2020, IdwAngle::Doubled);
            let got = sar_filter_burn_core(&dbl, &z, rows, cols, device);
            crate::testutil::assert_matches_cpu(&dbl, &z, rows, cols, &got, 1e-5);
        }
    }

    #[test]
    fn sar_filter_burn_cpu() { check_pipeline(&Device::flex()); }

    /// `phasor_on_device` equals the CPU's $\cos\psi + j\sin\psi$, $\psi = \arg z$, to $f\_{32}$
    /// rounding, has $\vert e^{j\psi} \vert = 1$, maps $z = 0 \mapsto 1$ and survives
    /// $\vert z \vert \in \\{10^{-30}, 10^{30}\\}$ (where an unscaled $\vert z \vert^2$ would
    /// underflow / overflow in $f\_{32}$).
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
        fn sar_filter_burn_gpu() { check_pipeline(&gpu()); }

        #[test]
        fn phasor_on_device_gpu() { check_phasor(&gpu()); }
    }
}
