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

use crate::model::vieira::{MaskList, Narrowed, PreMask, Selected, PRE_WINDOWS};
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

/// [`PreMask::narrow_down_all`] on `device` (GPU with feature `gpu`), computed in $f_{32}$.
///
/// At an interior centre every sample is inside the image, so each premask mean is a 2-D
/// cross-correlation with the 0/1 kernel $K_s$ of sector $s$:
///
/// $$\langle e^{j\psi} \rangle_s(j, i) = \frac{1}{\vert K_s \vert}
///   \sum_{\Delta y, \Delta x} K_s(\Delta y + e, \Delta x + e)\, e^{j\psi(j + \Delta y,\ i + \Delta x)}$$
///
/// evaluated as a single `conv2d` of the batch $(\Re, \Im)$ against the 4 kernels
/// ($[2, 1, R, C] \star [4, 1, N, N] \to [2, 4, R - 2e, C - 2e]$), followed by
/// $\vert \cdot \vert^2 = \Re^2 + \Im^2$ and an `argmax` over the sectors.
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
    let e = (N / 2) as i32;

    // $K_s$, accumulated so a repeated offset would count twice, as in the sequential sum.
    let mut k = vec![0f32; PRE_WINDOWS * N * N];
    for q in 0..PRE_WINDOWS {
        pre.iter_win(q, |dx, dy| k[(q * N + (dy + e) as usize) * N + (dx + e) as usize] += 1.0);
    }
    let n = pre.len(0) as f32; // $\vert K_s \vert$, equal for all sectors

    let f = |v: Vec<f32>, shape: [usize; 4]| Tensor::<4>::from_data(TensorData::new(v, shape), (device, DType::F32));
    let mut x: Vec<f32> = z.iter().map(|v| v.re as f32).collect();
    x.extend(z.iter().map(|v| v.im as f32));
    let x = f(x, [2, 1, rows, cols]);
    let w = f(k, [PRE_WINDOWS, 1, N, N]);

    // $[2, 4, R', C']$ sums -> $\vert \text{mean} \vert^2$ as $[4, R', C']$.
    let sums = conv2d(x, w, None, ConvOptions::new([1, 1], [0, 0], [1, 1], 1)) / n;
    let m2 = sums.powi_scalar(2).sum_dim(0).reshape([PRE_WINDOWS, out_r, out_c]);

    let sector: Tensor<3, Int> = m2.clone().argmax(0);
    let best = m2.max_dim(0).sqrt();

    let sector = sector.into_data().convert::<i64>().try_into_vec::<i64>().expect("sector readback");
    let mag = best.into_data().try_into_vec::<f32>().expect("magnitude readback");

    let out: Vec<Narrowed> = sector
        .into_iter()
        .zip(mag)
        .map(|(s, m)| {
            let s = s as usize;
            Narrowed { sector: s, window: pre.sector_center_window(s), magnitude: m as f64 }
        })
        .collect();
    Array2::from_shape_vec((out_r, out_c), out).unwrap()
}

/// [`MaskList::select_all`] on `device` (GPU with feature `gpu`), computed in $f_{32}$.
///
/// The directional window $q$ differs per centre, so all $m + 1$ candidate means (the $m$
/// strips and $\Omega$) are evaluated as one `conv2d` with the normalised kernels
/// $K_q / \vert K_q \vert$:
///
/// $$[2, 1, R, C] \star [m + 1, 1, N, N] \to [2, m + 1, R', C'] \xrightarrow{\ \Re^2 + \Im^2\ } h^2 \in [m + 1, R', C']$$
///
/// then $h_q^2$ is picked per centre with a `gather` on the window index from `coarse`, and
/// $h_\Omega^2$ is channel $m$. Only those two $R' \times C'$ planes are read back. The
/// comparison $h_\Omega > h_q$ runs on the CPU, as in the sequential kernel.
///
/// `z` is the same $e^{j\psi}$ image passed to [`narrow_down_burn`]. Results agree with the
/// $f_{64}$ CPU versions up to $f_{32}$ rounding; the chosen window may differ only where
/// $h_q \approx h_\Omega$.
///
/// # Panics
///
/// If `coarse` is not the interior map of `z`.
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
    let (e, nw) = ((N / 2) as i32, mask.omni() + 1);
    assert!(coarse.iter().all(|n| n.window < nw), "coarse map holds an out-of-range window");

    // $K_q / \vert K_q \vert$ for $q \in [0, m]$, $\Omega$ last.
    let mut k = vec![0f32; nw * N * N];
    for q in 0..nw {
        let inv = 1.0 / mask.len(q) as f32;
        mask.iter_win(q, |dx, dy| k[(q * N + (dy + e) as usize) * N + (dx + e) as usize] += inv);
    }

    let f = |v: Vec<f32>, shape: [usize; 4]| Tensor::<4>::from_data(TensorData::new(v, shape), (device, DType::F32));
    let mut x: Vec<f32> = z.iter().map(|v| v.re as f32).collect();
    x.extend(z.iter().map(|v| v.im as f32));
    let x = f(x, [2, 1, rows, cols]);
    let w = f(k, [nw, 1, N, N]);

    // $[2, m + 1, R', C']$ means -> $h^2$ as $[m + 1, R', C']$.
    let means = conv2d(x, w, None, ConvOptions::new([1, 1], [0, 0], [1, 1], 1));
    let h2 = means.powi_scalar(2).sum_dim(0).reshape([nw, out_r, out_c]);

    let idx: Vec<i64> = coarse.iter().map(|n| n.window as i64).collect();
    let idx = Tensor::<3, Int>::from_data(TensorData::new(idx, [1, out_r, out_c]), device);
    let hq = h2.clone().gather(0, idx);
    let ho = h2.narrow(0, nw - 1, 1);

    let hq = hq.into_data().try_into_vec::<f32>().expect("h_q readback");
    let ho = ho.into_data().try_into_vec::<f32>().expect("h_omega readback");

    let out: Vec<Selected> = coarse
        .iter()
        .zip(hq.into_iter().zip(ho))
        .map(|(n, (hq, ho))| {
            let (window, h2) = if ho > hq { (nw - 1, ho) } else { (n.window, hq) };
            Selected { coarse: *n, window, magnitude: (h2 as f64).sqrt() }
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
    }
}
