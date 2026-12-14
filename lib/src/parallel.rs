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

use burn::tensor::{DType, Element, Tensor, TensorData};
use ndarray::{Array2, ArrayBase, Data, Ix2};
use num_complex::Complex;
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

    #[cfg(feature = "gpu")]
    mod gpu {
        use super::*;
        use burn::tensor::DeviceKind;

        fn gpu() -> Device { Device::wgpu(DeviceKind::DefaultDevice) }

        #[test]
        fn gen_phase_gpu_f32() { check_gen_phase::<f32>(&gpu(), 1e-5); }

        #[test]
        fn e_pow_phase_gpu_f32() { check_e_pow_phase::<f32>(&gpu(), 1e-5); }
    }
}
