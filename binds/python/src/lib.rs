#[pyo3::pymodule] 
mod filter {
    use pyo3::prelude::*;
    use pyo3::exceptions::{PyIndexError, PyValueError};
    use numpy::{PyReadonlyArray2, PyArray2, IntoPyArray, PyArrayMethods, PyUntypedArrayMethods};
    use num_complex::{Complex32, Complex64, Complex};
    use numpy::ndarray::{Array2, ArrayView2};
    use lib::{mask_list, Cancelled, model::vieira::{*, geometry::*}};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    /// Strip width $w$ used by every precomputed mask (Lee et al., 2020 default).
    const STRIP_WIDTH: f64 = 3.0;

    /// Object-safe view of a `MaskList<N, PP>`, so Python can pick $N$ at runtime.
    ///
    /// Only one virtual call per method: every inner loop stays inside the
    /// monomorphised `MaskList<N, PP>` code, so the compile-time trip counts are kept.
    trait DynMask: Sync {
        fn size(&self) -> usize;
        fn num_windows(&self) -> usize;
        fn angle(&self, q: usize) -> f64;
        fn len(&self, q: usize) -> usize;
        fn window(&self, q: usize) -> Vec<(i32, i32)>;
        fn pre_window(&self, s: usize) -> Vec<(i32, i32)>;
        fn pre_len(&self) -> usize;
        fn premask_of(&self, q: usize) -> usize;
        fn sector_windows(&self, s: usize) -> Vec<usize>;
        fn narrow_down(&self, get: &mut dyn FnMut(i32, i32) -> Option<Complex64>) -> Narrowed;
        fn omni(&self) -> usize;
        fn fits(&self, dim: (usize, usize), i: usize, j: usize) -> bool;
        fn mean_at(&self, q: usize, img: ArrayView2<'_, f64>, i: usize, j: usize) -> f64;
        fn cck(&self) -> Vec<f64>;
        fn stored_bytes(&self) -> usize;
        /// [`lib::sar_filter`] with this mask set as the window.
        fn sar_filter(&self, arr: &[Complex32], rows: usize, cols: usize, cancel: &AtomicBool) -> Result<Array2<Selected>, Cancelled>;
        /// [`lib::sar_filter_par`] with this mask set as the window.
        fn sar_filter_par(&self, arr: &[Complex32], rows: usize, cols: usize, block: (usize, usize), cancel: &AtomicBool) -> Result<Array2<Selected>, Cancelled>;
        /// [`lib::sar_filter_burn`] with this mask set as the window.
        #[cfg(feature = "burn")]
        fn sar_filter_burn(&self, arr: &[Complex32], rows: usize, cols: usize, dev: &lib::parallel::Device, cancel: &AtomicBool) -> Result<Array2<Selected>, Cancelled>;
        /// [`lib::gpu::sar_filter_gpu`] (native WGSL kernel) with this mask set as the window.
        #[cfg(feature = "gpu")]
        fn sar_filter_gpu(&self, arr: &[Complex32], rows: usize, cols: usize, gpu: &lib::gpu::Gpu, cancel: &AtomicBool) -> Result<Array2<Selected>, Cancelled>;
    }

    impl<const N: usize, const PP: usize> DynMask for MaskList<N, PP> {
        fn size(&self) -> usize { N }
        fn num_windows(&self) -> usize { MaskList::num_windows(self) }
        fn angle(&self, q: usize) -> f64 { MaskList::angle(self, q) }
        fn len(&self, q: usize) -> usize { MaskList::len(self, q) }
        fn window(&self, q: usize) -> Vec<(i32, i32)> {
            let mut v = Vec::with_capacity(MaskList::len(self, q));
            self.iter_win(q, |x, y| v.push((x, y)));
            v
        }
        fn pre_window(&self, s: usize) -> Vec<(i32, i32)> {
            let mut v = Vec::with_capacity(self.pre.len(s));
            self.pre.iter_win(s, |x, y| v.push((x, y)));
            v
        }
        fn pre_len(&self) -> usize { self.pre.len(0) }
        fn premask_of(&self, q: usize) -> usize { MaskList::premask_of(self, q) }
        fn sector_windows(&self, s: usize) -> Vec<usize> {
            let mut v = Vec::with_capacity(self.pre.sector_len());
            self.pre.iter_sector(s, |q| v.push(q));
            v
        }
        fn narrow_down(&self, get: &mut dyn FnMut(i32, i32) -> Option<Complex64>) -> Narrowed {
            self.pre.narrow_down_with(get)
        }
        fn omni(&self) -> usize { MaskList::omni(self) }
        fn fits(&self, dim: (usize, usize), i: usize, j: usize) -> bool { MaskList::<N, PP>::fits(dim, i, j) }
        fn mean_at(&self, q: usize, img: ArrayView2<'_, f64>, i: usize, j: usize) -> f64 {
            MaskList::mean_at(self, q, &img, i, j)
        }
        /// Expands the radial table back to the $N \times N$ matrix (row $= \Delta y$).
        fn cck(&self) -> Vec<f64> {
            let e = (N / 2) as i32;
            (-e..=e).flat_map(|dy| (-e..=e).map(move |dx| (dx, dy)))
                .map(|(dx, dy)| MaskList::cck(self, dx, dy))
                .collect()
        }
        fn stored_bytes(&self) -> usize { MaskList::stored_bytes(self) }
        fn sar_filter(&self, arr: &[Complex32], rows: usize, cols: usize, cancel: &AtomicBool) -> Result<Array2<Selected>, Cancelled> {
            lib::sar_filter_cancellable(self, arr, rows, cols, cancel)
        }
        fn sar_filter_par(&self, arr: &[Complex32], rows: usize, cols: usize, block: (usize, usize), cancel: &AtomicBool) -> Result<Array2<Selected>, Cancelled> {
            lib::sar_filter_par_cancellable(self, arr, rows, cols, block, cancel)
        }
        #[cfg(feature = "burn")]
        fn sar_filter_burn(&self, arr: &[Complex32], rows: usize, cols: usize, dev: &lib::parallel::Device, cancel: &AtomicBool) -> Result<Array2<Selected>, Cancelled> {
            lib::sar_filter_burn_cancellable(self, arr, rows, cols, dev, cancel)
        }
        #[cfg(feature = "gpu")]
        fn sar_filter_gpu(&self, arr: &[Complex32], rows: usize, cols: usize, gpu: &lib::gpu::Gpu, cancel: &AtomicBool) -> Result<Array2<Selected>, Cancelled> {
            lib::gpu::sar_filter_gpu_cancellable(self, arr, rows, cols, gpu, cancel)
        }
    }

    /// Contiguous row-major view of a 2-D array, or a Python `ValueError`.
    fn contiguous<'a, T: numpy::Element>(a: &'a PyReadonlyArray2<'_, T>) -> PyResult<&'a [T]> {
        a.as_slice().map_err(|_| PyValueError::new_err("array must be C-contiguous (use numpy.ascontiguousarray)"))
    }

    /// Error raised by `parallel=True` when the module was built without the `burn` feature.
    #[cfg(not(feature = "burn"))]
    fn no_burn<T>() -> PyResult<T> {
        Err(PyValueError::new_err("parallel=True needs the module built with `--features burn` (or `gpu`)"))
    }

    /// Execution targets of `sar_filter`, in fallback order:
    /// $\text{gpu} \to \text{burn} \to \text{cpu} \to \text{single}$.
    const DEVICES: [&str; 4] = ["gpu", "burn", "cpu", "single"];

    /// The native GPU kernel's context, created once; `None` if the module was built without
    /// `gpu` or no adapter works.
    #[cfg(feature = "gpu")]
    fn gpu_kernel() -> Option<&'static lib::gpu::Gpu> {
        static GPU: std::sync::OnceLock<Option<lib::gpu::Gpu>> = std::sync::OnceLock::new();
        GPU.get_or_init(|| std::panic::catch_unwind(lib::gpu::Gpu::new).ok().and_then(Result::ok)).as_ref()
    }
    #[cfg(not(feature = "gpu"))]
    fn gpu_kernel() -> Option<&'static ()> { None }

    /// Burn's wgpu device, probed once with a tiny `narrow_down_burn`; `None` if the module was
    /// built without `gpu` or no adapter works.
    #[cfg(feature = "gpu")]
    fn gpu_device() -> Option<&'static lib::parallel::Device> {
        static GPU: std::sync::OnceLock<Option<lib::parallel::Device>> = std::sync::OnceLock::new();
        GPU.get_or_init(|| {
            std::panic::catch_unwind(|| {
                let d = lib::parallel::Device::wgpu(Default::default());
                let z = numpy::ndarray::Array2::from_elem((11, 11), Complex64::new(1.0, 0.0));
                static M: MaskList<11, { total_pre_count::<11>(PRE_THICKNESS) }> = mask_list!(11, STRIP_WIDTH);
                lib::parallel::narrow_down_burn(&M.pre, &z, &d);
                d
            })
            .ok()
        })
        .as_ref()
    }
    #[cfg(not(feature = "gpu"))]
    fn gpu_device() -> Option<&'static ()> { None }

    /// Outcome of [`run_with_fallback`].
    enum Run {
        /// Result and the device that produced it.
        Done(Array2<Selected>, &'static str),
        /// The cancel flag was set (Ctrl-C).
        Cancelled,
        /// Every device failed.
        Failed,
    }

    /// Runs `sar_filter` on `device`, falling back along [`DEVICES`] on failure; stops at once
    /// when `cancel` is set. Returns the outcome and the reasons of each fallback.
    fn run_with_fallback(
        m: &'static dyn DynMask,
        data: &[Complex32],
        rows: usize,
        cols: usize,
        block: (usize, usize),
        device: &str,
        cancel: &AtomicBool,
    ) -> (Run, Vec<String>) {
        use std::panic::{catch_unwind, AssertUnwindSafe};
        let start = DEVICES.iter().position(|d| *d == device).unwrap_or(0);
        let mut why = Vec::new();
        for &dev in &DEVICES[start..] {
            let r = match dev {
                "gpu" => match gpu_kernel() {
                    #[cfg(feature = "gpu")]
                    Some(g) => catch_unwind(AssertUnwindSafe(|| m.sar_filter_gpu(data, rows, cols, g, cancel))).ok(),
                    #[cfg(not(feature = "gpu"))]
                    Some(_) => None,
                    None => { why.push("gpu unavailable (module built without `gpu`, or no working adapter)".into()); continue; }
                },
                "burn" => match gpu_device() {
                    #[cfg(feature = "gpu")]
                    Some(g) => catch_unwind(AssertUnwindSafe(|| m.sar_filter_burn(data, rows, cols, g, cancel))).ok(),
                    #[cfg(not(feature = "gpu"))]
                    Some(_) => None,
                    None => { why.push("burn unavailable (module built without `gpu`, or no working adapter)".into()); continue; }
                },
                "cpu" => catch_unwind(AssertUnwindSafe(|| m.sar_filter_par(data, rows, cols, block, cancel))).ok(),
                _ => catch_unwind(AssertUnwindSafe(|| m.sar_filter(data, rows, cols, cancel))).ok(),
            };
            match r {
                Some(Ok(r)) => return (Run::Done(r, dev), why),
                Some(Err(Cancelled)) => return (Run::Cancelled, why),
                None => why.push(format!("{dev} failed (panicked)")),
            }
        }
        (Run::Failed, why)
    }

    /// Runs `job` on a worker thread while this thread, without the GIL most of the time,
    /// polls Python's signal handlers every 20 ms. On Ctrl-C (`KeyboardInterrupt`, or any
    /// exception a signal handler raises) `cancel` is set, the worker is joined (it stops at its
    /// next check) and the exception is returned.
    fn interruptible<R: Send>(py: Python<'_>, cancel: &AtomicBool, job: impl FnOnce() -> R + Send) -> PyResult<R> {
        std::thread::scope(|sc| {
            let h = sc.spawn(job);
            let mut interrupted = None;
            while !h.is_finished() {
                py.detach(|| std::thread::sleep(Duration::from_millis(20)));
                if let Err(e) = py.check_signals() {
                    cancel.store(true, Ordering::Relaxed);
                    interrupted = Some(e);
                    break;
                }
            }
            let r = py.detach(|| h.join());
            match (interrupted, r) {
                (Some(e), _) => Err(e),
                (None, Ok(r)) => Ok(r),
                (None, Err(p)) => std::panic::resume_unwind(p),
            }
        })
    }

    /// Splits [`Selected`] results into the NumPy arrays
    /// `(sector, initial_window, premask_magnitude, refined_window, window, magnitude)`.
    fn selected_to_py<'py>(py: Python<'py>, r: Array2<Selected>) -> SelectedArrays<'py> {
        (
            r.mapv(|s| s.coarse.sector).into_pyarray(py),
            r.mapv(|s| s.coarse.window).into_pyarray(py),
            r.mapv(|s| s.coarse.magnitude).into_pyarray(py),
            r.mapv(|s| s.refined).into_pyarray(py),
            r.mapv(|s| s.window).into_pyarray(py),
            r.mapv(|s| s.magnitude).into_pyarray(py),
        )
    }

    type UsizeArray<'py> = Bound<'py, PyArray2<usize>>;
    type F64Array<'py> = Bound<'py, PyArray2<f64>>;
    type SelectedArrays<'py> = (UsizeArray<'py>, UsizeArray<'py>, F64Array<'py>, UsizeArray<'py>, UsizeArray<'py>, F64Array<'py>);

    /// Generates `lookup(n)`: one `static` `MaskList<n, PP>` per supported $N$,
    /// all built at compile time.
    macro_rules! supported_sizes {
        ($($n:literal),* $(,)?) => {
            /// Window sizes $N$ available from Python.
            const SUPPORTED: &[usize] = &[$($n),*];

            fn lookup(n: usize) -> Option<&'static dyn DynMask> {
                match n {
                    $($n => {
                        static M: MaskList<$n, { total_pre_count::<$n>(PRE_THICKNESS) }> =
                            mask_list!($n, STRIP_WIDTH);
                        Some(&M)
                    })*
                    _ => None,
                }
            }
        };
    }

    supported_sizes!(5, 7, 9, 11, 13, 15, 17, 19, 21);

    /// Directional masks of the refined Lee filter for an $N \times N$ window.
    ///
    /// `MaskList(size=11)`: $N$ defaults to $11$ ($11 \times 11$, Lee et al., 2020);
    /// any odd $N \in \{5, 7, \dots, 21\}$ is accepted.
    /// Holds $m = 2(N-1)$ fine windows $S_1(\theta_q)$, $\theta_q = \frac{q\pi}{m}$,
    /// plus 4 coarse premask windows (sectors $[\frac{s\pi}{4}, \frac{(s+1)\pi}{4}]$).
    #[pyclass(name = "MaskList", frozen)]
    struct PyMaskList {
        inner: &'static dyn DynMask,
    }

    impl PyMaskList {
        fn check_q(&self, q: usize) -> PyResult<()> {
            if q < self.inner.num_windows() { Ok(()) }
            else { Err(PyIndexError::new_err(format!("window {q} out of range 0..{}", self.inner.num_windows()))) }
        }
        /// Like `check_q`, but also accepts the omnidirectional window $q_\Omega = m$.
        fn check_q_omni(&self, q: usize) -> PyResult<()> {
            if q <= self.inner.omni() { Ok(()) }
            else { Err(PyIndexError::new_err(format!("window {q} out of range 0..={}", self.inner.omni()))) }
        }
        fn check_s(s: usize) -> PyResult<()> {
            if s < PRE_WINDOWS { Ok(()) }
            else { Err(PyIndexError::new_err(format!("sector {s} out of range 0..{PRE_WINDOWS}"))) }
        }
    }

    #[pymethods]
    impl PyMaskList {
        #[new]
        #[pyo3(signature = (size = 11))]
        fn new(size: usize) -> PyResult<Self> {
            lookup(size)
                .map(|inner| Self { inner })
                .ok_or_else(|| PyValueError::new_err(format!("unsupported size {size}, expected one of {SUPPORTED:?}")))
        }

        /// Supported window sizes $N$.
        #[staticmethod]
        fn supported_sizes() -> Vec<usize> { SUPPORTED.to_vec() }

        /// $N$ of the $N \times N$ window.
        #[getter]
        fn size(&self) -> usize { self.inner.size() }

        /// Strip width $w$.
        #[getter]
        fn width(&self) -> f64 { STRIP_WIDTH }

        /// $m = 2(N-1)$.
        fn num_windows(&self) -> usize { self.inner.num_windows() }

        fn __len__(&self) -> usize { self.inner.num_windows() }

        /// $\theta_q = \frac{q\pi}{m}$.
        fn angle(&self, q: usize) -> PyResult<f64> { self.check_q(q)?; Ok(self.inner.angle(q)) }

        /// Index of the $5 \times 5$ omnidirectional window $\Omega$: $q_\Omega = m$.
        #[getter]
        fn omni(&self) -> usize { self.inner.omni() }

        /// $\vert S_1(\theta_q) \vert$, or $\vert \Omega \vert = 25$ for $q = q_\Omega$.
        fn len(&self, q: usize) -> PyResult<usize> { self.check_q_omni(q)?; Ok(self.inner.len(q)) }

        /// Relative offsets $(\Delta x, \Delta y)$ of $S_1(\theta_q)$, or of $\Omega$ for $q = q_\Omega$.
        fn window(&self, q: usize) -> PyResult<Vec<(i32, i32)>> { self.check_q_omni(q)?; Ok(self.inner.window(q)) }

        fn __getitem__(&self, q: usize) -> PyResult<Vec<(i32, i32)>> { self.window(q) }

        /// All $m$ windows.
        fn windows(&self) -> Vec<Vec<(i32, i32)>> {
            (0..self.inner.num_windows()).map(|q| self.inner.window(q)).collect()
        }

        /// Relative offsets of premask (coarse) window $s \in \{0,1,2,3\}$.
        fn pre_window(&self, s: usize) -> PyResult<Vec<(i32, i32)>> { Self::check_s(s)?; Ok(self.inner.pre_window(s)) }

        /// Size of every premask window.
        fn pre_len(&self) -> usize { self.inner.pre_len() }

        /// Sector $s$ whose premask contains fine window $q$.
        fn premask_of(&self, q: usize) -> PyResult<usize> { self.check_q(q)?; Ok(self.inner.premask_of(q)) }

        /// Candidate fine windows of sector $s$ (both borders included).
        fn sector_windows(&self, s: usize) -> PyResult<Vec<usize>> { Self::check_s(s)?; Ok(self.inner.sector_windows(s)) }

        /// Coarse selection on $e^{j\psi_z}$ centred at column `i`, row `j`:
        /// returns `(sector, window, magnitude)` with magnitude
        /// $\vert \langle e^{j\psi_z} \rangle \vert_{max}$.
        fn narrow_down(&self, z: PyReadonlyArray2<Complex64>, i: usize, j: usize) -> (usize, usize, f64) {
            let z = z.as_array();
            let r = self.inner.narrow_down(&mut |dx, dy| {
                let px = i.checked_add_signed(dx as isize)?;
                let py = j.checked_add_signed(dy as isize)?;
                z.get((py, px)).copied()
            });
            (r.sector, r.window, r.magnitude)
        }

        /// Mean of `img` over window $q$ ($S_1(\theta_q)$, or $\Omega$ for $q = q_\Omega$)
        /// centred at column `i`, row `j`. The whole $N \times N$ window must lie inside `img`
        /// (`IndexError` otherwise); any memory layout is accepted.
        fn mean_at(&self, q: usize, img: PyReadonlyArray2<f64>, i: usize, j: usize) -> PyResult<f64> {
            self.check_q_omni(q)?;
            let img = img.as_array();
            if !self.inner.fits(img.dim(), i, j) {
                return Err(PyIndexError::new_err(format!(
                    "window centred at (col {i}, row {j}) leaves the {:?} image", img.dim()
                )));
            }
            Ok(self.inner.mean_at(q, img, i, j))
        }

        /// $C_{ck} = \frac{1}{\sqrt{(c_x - k_x)^2 + (c_y - k_y)^2}}$ as an $N \times N$ array.
        fn cck<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
            let n = self.inner.size();
            Ok(numpy::PyArray1::from_vec(py, self.inner.cck()).reshape([n, n])?)
        }

        /// Bytes of point storage kept in memory.
        fn stored_bytes(&self) -> usize { self.inner.stored_bytes() }

        /// [`sar_filter`] with this window; see the module function.
        #[pyo3(signature = (z, device = "gpu", block = lib::DEFAULT_BLOCK, same = false))]
        fn sar_filter<'py>(
            &self,
            py: Python<'py>,
            z: PyReadonlyArray2<Complex32>,
            device: &str,
            block: (usize, usize),
            same: bool,
        ) -> PyResult<SelectedArrays<'py>> {
            if !DEVICES.contains(&device) {
                return Err(PyValueError::new_err(format!("device must be one of {DEVICES:?}, got {device:?}")));
            }
            let (rows, cols) = { let s = z.shape(); (s[0], s[1]) };
            let data = contiguous(&z)?;
            // `same=True`: pad by $e$ first (symmetric), so the output is $(R, C)$.
            let padded;
            let (data, rows, cols) = if same {
                let (v, r, c) = lib::pad_symmetric(data, rows, cols, self.inner.size() / 2);
                padded = v;
                (&padded[..], r, c)
            } else {
                (data, rows, cols)
            };
            let inner = self.inner;
            // Runs on a worker thread without the GIL; Ctrl-C cancels it.
            let cancel = AtomicBool::new(false);
            let (r, why) = interruptible(py, &cancel, || run_with_fallback(inner, data, rows, cols, block, device, &cancel))?;
            if let Run::Done(_, used) = &r && *used != device {
                let msg = std::ffi::CString::new(format!("sar_filter: {}; fell back to {used:?}", why.join("; "))).unwrap();
                PyErr::warn(py, &py.get_type::<pyo3::exceptions::PyRuntimeWarning>(), &msg, 1)?;
            }
            match r {
                Run::Done(r, _) => Ok(selected_to_py(py, r)),
                // Only reachable if the flag was set without a pending signal exception.
                Run::Cancelled => Err(pyo3::exceptions::PyKeyboardInterrupt::new_err("sar_filter cancelled")),
                Run::Failed => Err(pyo3::exceptions::PyRuntimeError::new_err(format!("sar_filter failed: {}", why.join("; ")))),
            }
        }

        fn __repr__(&self) -> String {
            format!("MaskList(size={}, width={STRIP_WIDTH})", self.inner.size())
        }
    }

    #[pyo3::pymodule] 
    mod interferogram {
        use super::*;

        /// $\psi = \arg z = \operatorname{atan2}(\Im z, \Re z)$ per pixel.
        ///
        /// Rust Complex32 is Python Complex64 (`numpy.complex64`).
        /// `parallel=True` runs it with Burn (GPU when built with `--features gpu`).
        #[pyfunction]
        #[pyo3(signature = (ptr, parallel = false))]
        fn gen_phase<'py>(py: Python<'py>, ptr: PyReadonlyArray2<Complex32>, parallel: bool) -> PyResult<Bound<'py, PyArray2<f32>>> {
            let (rows, cols) = { let s = ptr.shape(); (s[0], s[1]) };
            let data = contiguous(&ptr)?;

            let res = if parallel {
                #[cfg(feature = "burn")]
                { lib::parallel::gen_phase(data, rows, cols, &lib::parallel::default_device()) }
                #[cfg(not(feature = "burn"))]
                { return no_burn(); }
            } else {
                lib::interferogram::gen_phase(data, rows, cols)
            };

            Ok(res.into_pyarray(py))
        }
    }

    /// $e^{j\psi} = \cos\psi + j\sin\psi$ per pixel.
    ///
    /// `parallel=True` runs it with Burn (GPU when built with `--features gpu`).
    #[pyfunction]
    #[pyo3(signature = (ptr, parallel = false))]
    fn e_pow_phase<'py>(py: Python<'py>, ptr: PyReadonlyArray2<f32>, parallel: bool) -> PyResult<Bound<'py, PyArray2<Complex<f32>>>> {
        let matrix = ptr.as_array();

        let res = if parallel {
            #[cfg(feature = "burn")]
            { lib::parallel::e_pow_phase(&matrix, &lib::parallel::default_device()) }
            #[cfg(not(feature = "burn"))]
            { return no_burn(); }
        } else {
            lib::e_pow_phase(&matrix)
        };

        Ok(res.into_pyarray(py))
    }

    /*
    #[pyfunction]
    fn e_mean_phase<'py>(py: Python<'py>, ptr: PyReadonlyArray2<Complex32>) -> Bound<'py, PyArray2<Complex32>>{
        let matrix = ptr.as_array();

        let shape = matrix.shape();
        let (rows, cols) = (shape[0], shape[1]);

       let res = lib::e_mean_phase::<f32, {lib::model::vieira::window9x9::N}>(ptr.as_slice().expect("Acess to memory is not contigounos"), cols, rows);

        PyArray2::from_vec2(py, &res).unwrap()
    }*/

    /// Window selection of the refined Lee filter (Lee et al., 2020) with an $N \times N$ window
    /// (`size` $= N$, odd, in `MaskList.supported_sizes()`): the coarse premask direction, the
    /// IDW refinement of that direction (eqs. 8–11, doubled angle), then the refined directional
    /// window vs. the $5 \times 5$ omnidirectional one.
    ///
    /// With $e = \lfloor N/2 \rfloor$, only the centres whose whole window lies inside the image
    /// are visited: column $i \in [e, C - e)$, row $j \in [e, R - e)$. Returns
    /// `(sector, initial_window, premask_magnitude, refined_window, window, magnitude)`:
    ///
    /// * `sector`, `initial_window`, `premask_magnitude`: the coarse step,
    ///   $\vert \langle e^{j\psi_z} \rangle \vert_{max}$ over the 4 premask windows;
    /// * `refined_window`: $q^* \in [0, m)$ from the IDW over the coarse map;
    /// * `window`: the window used for filtering, $q^*$ or $q_\Omega = m$ (`MaskList.omni`);
    /// * `magnitude`: $\vert \langle e^{j\psi_z} \rangle \vert$ over `window`;
    ///
    /// six arrays of shape $(R - 2e, C - 2e)$ where
    /// `[r, c]` belongs to pixel $(j, i) = (r + e, c + e)$ (empty if the image is smaller than
    /// the window).
    ///
    /// With `same=True` the input is first padded by $e$ with `pad_symmetric` (identical to
    /// `numpy.pad(z, e, mode="symmetric")`), and the six arrays have the shape $(R, C)$ of the
    /// input.
    ///
    /// `device` selects where it runs, falling back in the order
    /// $\text{gpu} \to \text{burn} \to \text{cpu} \to \text{single}$ (with a `RuntimeWarning`) if it
    /// fails:
    ///
    /// * `"gpu"` (default): native WGSL kernel on wgpu (`lib::gpu`), $e^{j\psi}$ computed on the
    ///   device, $f_{32}$; values within $\approx 10^{-5}$ of the CPU versions, decisions may differ
    ///   only on numerical near-ties.
    /// * `"burn"`: the same selection as Burn `conv2d`s on wgpu, $f_{32}$ (slower; kept for
    ///   comparison).
    /// * `"cpu"`: all cores (rayon) in tiles of `block` $= (b_h, b_w)$ centres, $f_{64}$,
    ///   bit-identical to `"single"`.
    /// * `"single"`: one thread, $f_{64}$.
    #[pyfunction]
    #[pyo3(signature = (ptr, size = 11, device = "gpu", block = lib::DEFAULT_BLOCK, same = false))]
    fn sar_filter<'py>(
        py: Python<'py>,
        ptr: PyReadonlyArray2<Complex32>,
        size: usize,
        device: &str,
        block: (usize, usize),
        same: bool,
    ) -> PyResult<SelectedArrays<'py>> {
        PyMaskList::new(size)?.sar_filter(py, ptr, device, block, same)
    }

    /// Pads a complex image by `p` on every side, mirroring the edge sample, exactly like
    /// `numpy.pad(z, p, mode="symmetric")`. `sar_filter(..., same=True)` uses it with
    /// $p = \lfloor N/2 \rfloor$.
    #[pyfunction]
    fn pad_symmetric<'py>(py: Python<'py>, z: PyReadonlyArray2<Complex32>, p: usize) -> PyResult<Bound<'py, PyArray2<Complex32>>> {
        let (rows, cols) = { let s = z.shape(); (s[0], s[1]) };
        let (v, r, c) = lib::pad_symmetric(contiguous(&z)?, rows, cols, p);
        Ok(numpy::PyArray1::from_vec(py, v).reshape([r, c])?)
    }

    /// Devices `sar_filter` can use right now, in fallback order.
    #[pyfunction]
    fn available_devices() -> Vec<&'static str> {
        DEVICES
            .into_iter()
            .filter(|d| match *d {
                "gpu" => gpu_kernel().is_some(),
                "burn" => gpu_device().is_some(),
                _ => true,
            })
            .collect()
    }
}


