#[pyo3::pymodule] 
mod insar_phase_filter {
    use pyo3::prelude::*;
    use pyo3::exceptions::{PyIndexError, PyValueError};
    use pyo3::PyTypeInfo;
    use numpy::{PyReadonlyArray2, PyArray2, IntoPyArray, PyArrayMethods, PyUntypedArrayMethods};
    use num_complex::{Complex32, Complex64, Complex};
    use numpy::ndarray::{Array2, ArrayView2};
    use lib::{mask_list, Cancelled, model::vieira::*};
    use lib::model::{lee::{LeeWindows, LEE2020}, windows::{IdwAngle, WindowSet, WithIdw}};
    use lib::model::mmse::Filtered;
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
        fn screen_angle(&self, q: usize) -> f64;
        /// The pipeline of this mask set.
        fn filter(&self) -> &dyn DynFilter;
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
        fn screen_angle(&self, q: usize) -> f64 { WindowSet::screen_angle(self, q) }
        fn filter(&self) -> &dyn DynFilter { self }
    }

    /// Object-safe view of the pipeline of any [`WindowSet`] (vieira's `MaskList<N, PP>`, the
    /// paper's `LeeWindows`), with the IDW averaging chosen at call time: `None` keeps the window
    /// set's default ([`WindowSet::idw_angle`]), `Some(mode)` runs it through [`WithIdw`]. One
    /// dynamic call per image; everything inside is monomorphised.
    trait DynFilter: Sync {
        fn side(&self) -> usize;
        fn sar_filter(&self, arr: &[Complex32], rows: usize, cols: usize, idw: Option<IdwAngle>, cancel: &AtomicBool) -> Result<Array2<Selected>, Cancelled>;
        fn sar_filter_par(&self, arr: &[Complex32], rows: usize, cols: usize, block: (usize, usize), idw: Option<IdwAngle>, cancel: &AtomicBool) -> Result<Array2<Selected>, Cancelled>;
        #[cfg(feature = "gpu")]
        fn sar_filter_gpu(&self, arr: &[Complex32], rows: usize, cols: usize, gpu: &lib::gpu::Gpu, idw: Option<IdwAngle>, precision: Option<lib::gpu::GpuPrecision>, cancel: &AtomicBool) -> Result<Array2<Selected>, Cancelled>;
        /// [`lib::lee2020_filter_cancellable`] (CPU; `parallel` selects rayon).
        #[allow(clippy::too_many_arguments)]
        fn lee2020_filter(&self, arr: &[Complex32], coherence: Option<&[f64]>, rows: usize, cols: usize, noise: &lib::noise::NoiseStats, opts: &lib::FilterOptions, idw: Option<IdwAngle>, parallel: bool, cancel: &AtomicBool) -> Result<Array2<Filtered>, Cancelled>;
        /// [`lib::gpu::lee2020_filter_gpu_cancellable`] (native WGSL kernel).
        #[cfg(feature = "gpu")]
        #[allow(clippy::too_many_arguments)]
        fn lee2020_filter_gpu(&self, arr: &[Complex32], coherence: Option<&[f64]>, rows: usize, cols: usize, noise: &lib::noise::NoiseStats, opts: &lib::FilterOptions, idw: Option<IdwAngle>, gpu: &lib::gpu::Gpu, precision: lib::gpu::GpuPrecision, cancel: &AtomicBool) -> Result<lib::gpu::FilteredPlanes, Cancelled>;
    }

    /// `$call` on the window set itself, or wrapped in [`WithIdw`] when an IDW mode is given.
    macro_rules! with_idw {
        ($w:expr, $idw:expr, |$m:ident| $call:expr) => {
            match $idw {
                None => { let $m = $w; $call }
                Some(mode) => { let $m = &WithIdw::new($w, mode); $call }
            }
        };
    }

    impl<W: WindowSet> DynFilter for W {
        fn side(&self) -> usize { W::SIDE }
        fn lee2020_filter(&self, arr: &[Complex32], coherence: Option<&[f64]>, rows: usize, cols: usize, noise: &lib::noise::NoiseStats, opts: &lib::FilterOptions, idw: Option<IdwAngle>, parallel: bool, cancel: &AtomicBool) -> Result<Array2<Filtered>, Cancelled> {
            with_idw!(self, idw, |m| lib::lee2020_filter_cancellable(m, arr, coherence, rows, cols, noise, opts, parallel, cancel))
        }
        #[cfg(feature = "gpu")]
        fn lee2020_filter_gpu(&self, arr: &[Complex32], coherence: Option<&[f64]>, rows: usize, cols: usize, noise: &lib::noise::NoiseStats, opts: &lib::FilterOptions, idw: Option<IdwAngle>, gpu: &lib::gpu::Gpu, precision: lib::gpu::GpuPrecision, cancel: &AtomicBool) -> Result<lib::gpu::FilteredPlanes, Cancelled> {
            // planes straight from the GPU: no per-centre records on the host
            with_idw!(self, idw, |m| lib::gpu::lee2020_filter_gpu_planes_with_precision(m, arr, coherence, rows, cols, noise, opts, gpu, lib::gpu::Outputs::All, Some(precision), cancel))
        }
        fn sar_filter(&self, arr: &[Complex32], rows: usize, cols: usize, idw: Option<IdwAngle>, cancel: &AtomicBool) -> Result<Array2<Selected>, Cancelled> {
            with_idw!(self, idw, |m| lib::sar_filter_cancellable(m, arr, rows, cols, cancel))
        }
        fn sar_filter_par(&self, arr: &[Complex32], rows: usize, cols: usize, block: (usize, usize), idw: Option<IdwAngle>, cancel: &AtomicBool) -> Result<Array2<Selected>, Cancelled> {
            with_idw!(self, idw, |m| lib::sar_filter_par_cancellable(m, arr, rows, cols, block, cancel))
        }
        #[cfg(feature = "gpu")]
        fn sar_filter_gpu(&self, arr: &[Complex32], rows: usize, cols: usize, gpu: &lib::gpu::Gpu, idw: Option<IdwAngle>, precision: Option<lib::gpu::GpuPrecision>, cancel: &AtomicBool) -> Result<Array2<Selected>, Cancelled> {
            with_idw!(self, idw, |m| lib::gpu::sar_filter_gpu_with_precision(m, arr, rows, cols, gpu, precision, cancel))
        }
    }

    /// `"literal"` / `"doubled"` / `None` (the model's default).
    fn parse_idw(idw: Option<&str>) -> PyResult<Option<IdwAngle>> {
        match idw {
            None => Ok(None),
            Some("literal") => Ok(Some(IdwAngle::Literal)),
            Some("doubled") => Ok(Some(IdwAngle::Doubled)),
            Some(o) => Err(PyValueError::new_err(format!("idw must be \"literal\", \"doubled\" or None, got {o:?}"))),
        }
    }

    /// The GPU arithmetic: `None` (the default, double-$f\_{32}$ `"df64"`) or `"f32"` / `"df64-sums"` / `"df64"`.
    #[cfg(feature = "gpu")]
    fn parse_precision(p: Option<&str>) -> PyResult<(lib::gpu::GpuPrecision, bool)> {
        match p {
            None => Ok((lib::gpu::GpuPrecision::default(), false)),
            Some(s) => lib::gpu::GpuPrecision::parse(s)
                .map(|p| (p, true))
                .ok_or_else(|| PyValueError::new_err(format!("precision must be \"f32\", \"df64-sums\", \"df64\" or None, got {s:?}"))),
        }
    }
    #[cfg(not(feature = "gpu"))]
    fn parse_precision(p: Option<&str>) -> PyResult<((), bool)> {
        match p {
            None | Some("f32" | "df64-sums" | "df64") => Ok(((), p.is_some())),
            Some(s) => Err(PyValueError::new_err(format!("precision must be \"f32\", \"df64-sums\", \"df64\" or None, got {s:?}"))),
        }
    }

    /// The precision the GPU `g` runs `requested` in: itself, or `"f32"` when df64 fails the
    /// device's self-test (a `RuntimeWarning` for the default request, a `RuntimeError` for an
    /// explicit one).
    #[cfg(feature = "gpu")]
    fn gpu_precision(py: Python<'_>, g: &lib::gpu::Gpu, (requested, explicit): (lib::gpu::GpuPrecision, bool), what: &str) -> PyResult<lib::gpu::GpuPrecision> {
        if !requested.is_df64() {
            return Ok(requested);
        }
        match py.detach(|| g.df64_check()) {
            lib::gpu::Df64Check::Ok { .. } => Ok(requested),
            lib::gpu::Df64Check::Failed(e) if explicit => {
                Err(pyo3::exceptions::PyRuntimeError::new_err(format!("{what}: precision={:?} unavailable, double-f32 fails its self-test on this GPU: {e}", requested.name())))
            }
            lib::gpu::Df64Check::Failed(e) => {
                let msg = std::ffi::CString::new(format!("{what}: double-f32 fails its self-test on this GPU ({e}); running in f32")).unwrap();
                PyErr::warn(py, &py.get_type::<pyo3::exceptions::PyRuntimeWarning>(), &msg, 1)?;
                Ok(lib::gpu::GpuPrecision::F32)
            }
        }
    }

    /// Contiguous row-major view of a 2-D array, or a Python `ValueError`.
    fn contiguous<'a, T: numpy::Element>(a: &'a PyReadonlyArray2<'_, T>) -> PyResult<&'a [T]> {
        a.as_slice().map_err(|_| PyValueError::new_err("array must be C-contiguous (use numpy.ascontiguousarray)"))
    }

    /// Result of `lee2020_filter` per device: CPU records or GPU planes.
    enum Res {
        Cpu(Array2<Filtered>),
        #[cfg(feature = "gpu")]
        Gpu(lib::gpu::FilteredPlanes),
    }

    /// Execution targets of `sar_filter`, in fallback order:
    /// $\text{gpu} \to \text{cpu} \to \text{single}$.
    const DEVICES: [&str; 3] = ["gpu", "cpu", "single"];

    /// The native GPU kernel's context, created once; `None` if the module was built without
    /// `gpu` or no adapter works.
    #[cfg(feature = "gpu")]
    fn gpu_kernel() -> Option<&'static lib::gpu::Gpu> {
        static GPU: std::sync::OnceLock<Option<lib::gpu::Gpu>> = std::sync::OnceLock::new();
        GPU.get_or_init(|| std::panic::catch_unwind(lib::gpu::Gpu::new).ok().and_then(Result::ok)).as_ref()
    }
    #[cfg(not(feature = "gpu"))]
    fn gpu_kernel() -> Option<&'static ()> { None }

    /// The precision type of the `gpu` feature (`()` without it).
    #[cfg(feature = "gpu")]
    type GpuPrec = lib::gpu::GpuPrecision;
    #[cfg(not(feature = "gpu"))]
    type GpuPrec = ();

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
    #[allow(clippy::too_many_arguments)]
    fn run_with_fallback(
        m: &dyn DynFilter,
        data: &[Complex32],
        rows: usize,
        cols: usize,
        block: (usize, usize),
        device: &str,
        idw: Option<IdwAngle>,
        precision: Option<GpuPrec>,
        cancel: &AtomicBool,
    ) -> (Run, Vec<String>) {
        use std::panic::{catch_unwind, AssertUnwindSafe};
        let start = DEVICES.iter().position(|d| *d == device).unwrap_or(0);
        let mut why = Vec::new();
        for &dev in &DEVICES[start..] {
            let r = match dev {
                "gpu" => match gpu_kernel() {
                    #[cfg(feature = "gpu")]
                    Some(g) => catch_unwind(AssertUnwindSafe(|| m.sar_filter_gpu(data, rows, cols, g, idw, precision, cancel))).ok(),
                    #[cfg(not(feature = "gpu"))]
                    Some(_) => None,
                    None => { why.push("gpu unavailable (module built without `gpu`, or no working adapter)".into()); continue; }
                },
                "cpu" => catch_unwind(AssertUnwindSafe(|| m.sar_filter_par(data, rows, cols, block, idw, cancel))).ok(),
                _ => catch_unwind(AssertUnwindSafe(|| m.sar_filter(data, rows, cols, idw, cancel))).ok(),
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

    /// The body of every `sar_filter`: checks `device`, pads (`same=True`), runs
    /// [`run_with_fallback`] on a worker thread (Ctrl-C cancels it) and warns on a fallback.
    #[allow(clippy::too_many_arguments)]
    fn run_filter<'py>(
        py: Python<'py>,
        f: &dyn DynFilter,
        z: PyReadonlyArray2<Complex32>,
        device: &str,
        block: (usize, usize),
        same: bool,
        idw: Option<IdwAngle>,
        precision: Option<&str>,
    ) -> PyResult<SelectedArrays<'py>> {
        if !DEVICES.contains(&device) {
            return Err(PyValueError::new_err(format!("device must be one of {DEVICES:?}, got {device:?}")));
        }
        let (rows, cols) = { let s = z.shape(); (s[0], s[1]) };
        let data = contiguous(&z)?;
        // `same=True`: pad by $e$ first (symmetric), so the output is $(R, C)$.
        let padded;
        let (data, rows, cols) = if same {
            let (v, r, c) = lib::pad_symmetric(data, rows, cols, f.side() / 2);
            padded = v;
            (&padded[..], r, c)
        } else {
            (data, rows, cols)
        };
        // Runs on a worker thread without the GIL; Ctrl-C cancels it.
        let requested = parse_precision(precision)?;
        #[cfg(feature = "gpu")]
        let prec = match gpu_kernel() {
            Some(g) if device == "gpu" => Some(gpu_precision(py, g, requested, "sar_filter")?),
            _ => None,
        };
        #[cfg(not(feature = "gpu"))]
        let prec = { let _ = requested; None };
        let cancel = AtomicBool::new(false);
        let (r, why) = interruptible(py, &cancel, || run_with_fallback(f, data, rows, cols, block, device, idw, prec, &cancel))?;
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

    /// Masks of size `n` and strip width `w`: every size has [`STRIP_WIDTH`]; 9 and 11 also every
    /// width of `lib::model::vieira::STRIP_WIDTHS` (compiled in the library).
    fn lookup_width(n: usize, w: f64) -> PyResult<&'static dyn DynMask> {
        use lib::model::vieira::{STRIPS11, STRIPS9, STRIP_WIDTHS};
        let i = STRIP_WIDTHS.iter().position(|&x| x == w);
        let found: Option<&'static dyn DynMask> = match (n, i) {
            (9, Some(i)) => Some(&STRIPS9[i]),
            (11, Some(i)) => Some(&STRIPS11[i]),
            _ if w == STRIP_WIDTH => lookup(n),
            _ => None,
        };
        found.ok_or_else(|| {
            if lookup(n).is_none() {
                PyValueError::new_err(format!("unsupported size {n}, expected one of {SUPPORTED:?}"))
            } else {
                PyValueError::new_err(format!("unsupported width {w} for size {n}: every size has {STRIP_WIDTH}; sizes 9 and 11 also have {STRIP_WIDTHS:?}"))
            }
        })
    }

    /// Directional masks of the refined Lee filter for an $N \times N$ window.
    ///
    /// `MaskList(size=11)`: $N$ defaults to $11$ ($11 \times 11$, Lee et al., 2020);
    /// any odd $N \in \{5, 7, \dots, 21\}$ is accepted.
    /// Holds $m = 2(N-1)$ fine windows $S_1(\theta_q)$, $\theta_q = \frac{q\pi}{m}$,
    /// plus 4 coarse premask windows (sectors $[\frac{s\pi}{4}, \frac{(s+1)\pi}{4}]$).
    #[pyclass(name = "MaskList", frozen)]
    struct PyMaskList {
        inner: &'static dyn DynMask,
        width: f64,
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
        #[pyo3(signature = (size = DEFAULT_SIZE, width = None))]
        fn new(size: usize, width: Option<f64>) -> PyResult<Self> {
            let width = width.unwrap_or(STRIP_WIDTH);
            Ok(Self { inner: lookup_width(size, width)?, width })
        }

        /// Strip widths available for `size` (always includes the default 3.0).
        #[staticmethod]
        fn supported_widths(size: usize) -> Vec<f64> {
            if size == 9 || size == 11 { lib::model::vieira::STRIP_WIDTHS.to_vec() } else { vec![STRIP_WIDTH] }
        }

        /// Supported window sizes $N$.
        #[staticmethod]
        fn supported_sizes() -> Vec<usize> { SUPPORTED.to_vec() }

        /// $N$ of the $N \times N$ window.
        #[getter]
        fn size(&self) -> usize { self.inner.size() }

        /// Strip width $w$.
        #[getter]
        fn width(&self) -> f64 { self.width }

        /// $m = 2(N-1)$.
        fn num_windows(&self) -> usize { self.inner.num_windows() }

        fn __len__(&self) -> usize { self.inner.num_windows() }

        /// $\theta_q = \frac{q\pi}{m}$.
        fn angle(&self, q: usize) -> PyResult<f64> { self.check_q(q)?; Ok(self.inner.angle(q)) }

        /// Direction of window $q$ counter-clockwise on screen ($y$ up), in $[0, \pi)$:
        /// $(\pi - \theta_q) \bmod \pi$, since `angle` is measured in $(x, \text{row})$
        /// coordinates. Comparable with `LeeWindows.screen_angle`.
        fn screen_angle(&self, q: usize) -> PyResult<f64> { self.check_q(q)?; Ok(self.inner.screen_angle(q)) }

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

        /// [`sar_filter`] with this window; see the module function. `idw`: `None` (doubled, this
        /// model's default), `"literal"` or `"doubled"`.
        #[pyo3(signature = (z, device = "gpu", block = lib::DEFAULT_BLOCK, same = false, idw = None))]
        fn sar_filter<'py>(
            &self,
            py: Python<'py>,
            z: PyReadonlyArray2<Complex32>,
            device: &str,
            block: (usize, usize),
            same: bool,
            idw: Option<&str>,
        ) -> PyResult<SelectedArrays<'py>> {
            run_filter(py, self.inner.filter(), z, device, block, same, parse_idw(idw)?, None)
        }

        fn __repr__(&self) -> String {
            format!("MaskList(size={}, width={})", self.inner.size(), self.width)
        }
    }

    #[pyo3::pymodule] 
    mod interferogram {
        use super::*;

        /// $\psi = \arg z = \operatorname{atan2}(\Im z, \Re z)$ per pixel.
        ///
        /// Rust Complex32 is Python Complex64 (`numpy.complex64`).
        /// `parallel=True` runs it on all cores (rayon), bit-identical to the sequential version.
        #[pyfunction]
        #[pyo3(signature = (ptr, parallel = false))]
        fn gen_phase<'py>(py: Python<'py>, ptr: PyReadonlyArray2<Complex32>, parallel: bool) -> PyResult<Bound<'py, PyArray2<f32>>> {
            let (rows, cols) = { let s = ptr.shape(); (s[0], s[1]) };
            let data = contiguous(&ptr)?;

            let res = if parallel {
                lib::parallel::gen_phase(data, rows, cols)
            } else {
                lib::interferogram::gen_phase(data, rows, cols)
            };

            Ok(res.into_pyarray(py))
        }
    }

    /// $e^{j\psi} = \cos\psi + j\sin\psi$ per pixel.
    ///
    /// `parallel=True` runs it on all cores (rayon), bit-identical to the sequential version.
    #[pyfunction]
    #[pyo3(signature = (ptr, parallel = false))]
    fn e_pow_phase<'py>(py: Python<'py>, ptr: PyReadonlyArray2<f32>, parallel: bool) -> PyResult<Bound<'py, PyArray2<Complex<f32>>>> {
        let matrix = ptr.as_array();

        let res = if parallel {
            lib::parallel::e_pow_phase(&matrix)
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

    /// Window selection of the refined Lee filter (Lee et al., 2020) with an $N \times N$ window:
    /// the coarse direction from 4 preprocessing windows, the IDW refinement of that direction
    /// (eqs. 8–11), then the refined directional window vs. the $5 \times 5$ omnidirectional one.
    ///
    /// `model` chooses the windows:
    ///
    /// * `"vieira"` (default): geometric strips and bow-tie sectors for any `size` $= N$ in
    ///   `MaskList.supported_sizes()` (default $N = 9$); IDW on the doubled angle;
    /// * `"lee"`: the windows of the paper (Figs. 1–3, see `LeeWindows`), $11 \times 11$ only
    ///   (`size=None` or 11); IDW as eq. 9 is printed (`"literal"`).
    ///
    /// `idw` overrides the IDW averaging: `"literal"` ($\sum w e^{j\gamma}$, closest window, no
    /// wrap) or `"doubled"` ($\sum w e^{j2\gamma}$, halved); `None` keeps the model's default.
    ///
    /// With $e = \lfloor N/2 \rfloor$, only the centres whose whole window lies inside the image
    /// are visited: column $i \in [e, C - e)$, row $j \in [e, R - e)$. Returns
    /// `(sector, initial_window, premask_magnitude, refined_window, window, magnitude)`:
    ///
    /// * `sector`, `initial_window`, `premask_magnitude`: the coarse step,
    ///   $\vert \langle e^{j\psi_z} \rangle \vert_{max}$ over the 4 preprocessing windows;
    /// * `refined_window`: $q^* \in [0, m)$ from the IDW over the coarse map;
    /// * `window`: the window used for filtering, $q^*$ or $q_\Omega = m$ (`omni`);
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
    /// $\text{gpu} \to \text{cpu} \to \text{single}$ (with a `RuntimeWarning`) if it
    /// fails:
    ///
    /// * `"gpu"` (default): native WGSL kernel on wgpu (`lib::gpu`), $e^{j\psi}$ computed on the
    ///   device, in `precision` (see `lee2020_filter`): `None` / `"df64"` (default, double-$f_{32}$,
    ///   values within $\approx 10^{-13}$ of the CPU), `"df64-sums"` or `"f32"` (values within
    ///   $\approx 10^{-5}$, decisions may differ on numerical near-ties).
    /// * `"cpu"`: all cores (rayon) in tiles of `block` $= (b_h, b_w)$ centres, $f_{64}$,
    ///   bit-identical to `"single"`.
    /// * `"single"`: one thread, $f_{64}$.
    #[pyfunction]
    #[pyo3(signature = (ptr, size = None, device = "gpu", block = lib::DEFAULT_BLOCK, same = false, model = "vieira", idw = None, precision = None))]
    #[allow(clippy::too_many_arguments)]
    fn sar_filter<'py>(
        py: Python<'py>,
        ptr: PyReadonlyArray2<Complex32>,
        size: Option<usize>,
        device: &str,
        block: (usize, usize),
        same: bool,
        model: &str,
        idw: Option<&str>,
        precision: Option<&str>,
    ) -> PyResult<SelectedArrays<'py>> {
        let idw = parse_idw(idw)?;
        run_filter(py, window_set(model, size, None)?, ptr, device, block, same, idw, precision)
    }

    /// Default vieira window side: $9 \times 9$ (as accurate as the paper's windows and the
    /// fastest; `model_comparison.md`, `filter_validation.md`).
    const DEFAULT_SIZE: usize = 9;

    /// The window set of `model` (`"vieira"` / `"lee"`) and `size` (`None`: 9 for vieira, 11 for
    /// lee, the only size the paper's windows exist in).
    fn window_set(model: &str, size: Option<usize>, width: Option<f64>) -> PyResult<&'static dyn DynFilter> {
        use lib::model::vieira::{ADAPTIVE11, ADAPTIVE9, FIXED11, FIXED9, STRIP_WIDTHS};
        match model {
            "vieira" => {
                let n = size.unwrap_or(DEFAULT_SIZE);
                let i = width.map(|w| STRIP_WIDTHS.iter().position(|&x| x == w));
                match (n, i) {
                    // adaptive MMSE strip width (default), selection on the w = 3 strips
                    (9, None) => Ok(&ADAPTIVE9),
                    (11, None) => Ok(&ADAPTIVE11),
                    // manual: MMSE strips of one width, selection on the w = 3 strips
                    (9, Some(Some(i))) => Ok(&FIXED9[i]),
                    (11, Some(Some(i))) => Ok(&FIXED11[i]),
                    // other sizes: the w = 3 strips everywhere
                    _ => Ok(PyMaskList::new(n, width)?.inner.filter()),
                }
            }
            "lee" if width.is_some() => Err(PyValueError::new_err("width applies to model=\"vieira\" only (the paper's windows are fixed)")),
            "lee" => match size {
                None | Some(LeeWindows::SIDE) => Ok(&LEE2020),
                Some(s) => Err(PyValueError::new_err(format!("model=\"lee\" has 11x11 windows only, got size={s}"))),
            },
            o => Err(PyValueError::new_err(format!("model must be \"vieira\" or \"lee\", got {o:?}"))),
        }
    }

    /// The windows of Lee et al. (2020) as drawn in the paper (`lib::model::lee`): 4
    /// preprocessing windows (Fig. 1, $9 \times 9$), 20 directional windows (Fig. 2,
    /// $11 \times 11$) and the $5 \times 5$ omnidirectional window (Fig. 3), as offset lists
    /// $(\Delta x, \Delta y)$, $\Delta y$ = row offset (down). Angles are the paper's
    /// (counter-clockwise on screen).
    #[pyclass(name = "LeeWindows", frozen)]
    struct PyLeeWindows;

    impl PyLeeWindows {
        fn check_q(q: usize, omni: bool) -> PyResult<()> {
            let m = LeeWindows::NUM_WINDOWS;
            if q < m || (omni && q == m) { Ok(()) } else { Err(PyIndexError::new_err(format!("window {q} out of range"))) }
        }
        fn check_s(s: usize) -> PyResult<()> {
            if s < PRE_WINDOWS { Ok(()) } else { Err(PyIndexError::new_err(format!("sector {s} out of range 0..{PRE_WINDOWS}"))) }
        }
    }

    #[pymethods]
    impl PyLeeWindows {
        #[new]
        fn new() -> Self { Self }
        /// $N = 11$.
        #[getter]
        fn size(&self) -> usize { LeeWindows::SIDE }
        /// $m = 20$ directional windows.
        #[getter]
        fn num_windows(&self) -> usize { LeeWindows::NUM_WINDOWS }
        fn __len__(&self) -> usize { LeeWindows::NUM_WINDOWS }
        /// Index of $\Omega$, $m$.
        #[getter]
        fn omni(&self) -> usize { LEE2020.omni() }
        /// $\theta_q = q\pi/20$.
        fn angle(&self, q: usize) -> PyResult<f64> { Self::check_q(q, false)?; Ok(LEE2020.angle(q)) }
        /// Direction counter-clockwise on screen, in $[0, \pi)$ (equal to `angle` here).
        fn screen_angle(&self, q: usize) -> PyResult<f64> { Self::check_q(q, false)?; Ok(LEE2020.screen_angle(q)) }
        /// Number of points of window $q$ ($q = m$: $\Omega$).
        fn len(&self, q: usize) -> PyResult<usize> { Self::check_q(q, true)?; Ok(LEE2020.len(q)) }
        /// Offsets of window $q$ ($q = m$: $\Omega$).
        fn window(&self, q: usize) -> PyResult<Vec<(i32, i32)>> {
            Self::check_q(q, true)?;
            let mut v = Vec::new();
            LEE2020.iter_win(q, |x, y| v.push((x, y)));
            Ok(v)
        }
        /// Offsets of preprocessing window $s$.
        fn pre_window(&self, s: usize) -> PyResult<Vec<(i32, i32)>> {
            Self::check_s(s)?;
            let mut v = Vec::new();
            LEE2020.pre_iter(s, |x, y| v.push((x, y)));
            Ok(v)
        }
        /// $\gamma_s = 3\pi/32 + s\pi/4$.
        fn pre_angle(&self, s: usize) -> PyResult<f64> { Self::check_s(s)?; Ok(LEE2020.pre_angle(s)) }
        /// Initial window $q_0(s)$, the directional window closest to $\gamma_s$.
        fn initial_window(&self, s: usize) -> PyResult<usize> { Self::check_s(s)?; Ok(LEE2020.pre_window(s)) }
        /// Points read per centre by the coarse step (the union of the preprocessing windows and
        /// $\Omega$).
        #[getter]
        fn union_len(&self) -> usize { LEE2020.atoms().len() }
        /// `sar_filter(z, model="lee", ...)`.
        #[pyo3(signature = (z, device = "gpu", block = lib::DEFAULT_BLOCK, same = false, idw = None))]
        fn sar_filter<'py>(
            &self,
            py: Python<'py>,
            z: PyReadonlyArray2<Complex32>,
            device: &str,
            block: (usize, usize),
            same: bool,
            idw: Option<&str>,
        ) -> PyResult<SelectedArrays<'py>> {
            run_filter(py, &LEE2020, z, device, block, same, parse_idw(idw)?, None)
        }
        fn __repr__(&self) -> String { "LeeWindows()".into() }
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

    // ---- phase-noise models (lib::noise) ----------------------------------------------------

    /// Builds a phase-noise model: `"lee"` (Lee 1994, any real $L > 0$) or `"gierull"` (Gierull
    /// 2021, integer $L \ge 2$; a non-integer $L$ is rounded, as the "Fast noise reduction"
    /// paper does).
    fn noise_model(model: &str, looks: f64) -> PyResult<Box<dyn lib::noise::PhaseModel>> {
        match model {
            "lee" if looks > 0.0 && looks.is_finite() => Ok(Box::new(lib::noise::Lee::new(looks))),
            "gierull" if looks.round() >= 2.0 && looks.is_finite() => Ok(Box::new(lib::noise::Gierull::nearest(looks))),
            "lee" | "gierull" => Err(PyValueError::new_err(format!("invalid number of looks {looks} for model {model:?}"))),
            _ => Err(PyValueError::new_err(format!("model must be \"lee\" or \"gierull\", got {model:?}"))),
        }
    }

    /// Multilook phase pdf $f(\psi; \vert\rho\vert, L)$, $\theta = 0$, evaluated element-wise on `psi`
    /// (any shape). `model` is `"lee"` or `"gierull"`.
    #[pyfunction]
    #[pyo3(signature = (psi, rho, looks, model = "lee"))]
    fn noise_pdf<'py>(py: Python<'py>, psi: numpy::PyReadonlyArrayDyn<f64>, rho: f64, looks: f64, model: &str) -> PyResult<Bound<'py, numpy::PyArrayDyn<f64>>> {
        if !(0.0..1.0).contains(&rho.abs()) {
            return Err(PyValueError::new_err(format!("|rho| must be < 1, got {rho}")));
        }
        let m = noise_model(model, looks)?;
        Ok(psi.as_array().mapv(|x| m.pdf(x, rho)).into_pyarray(py))
    }

    /// Symmetrised Kullback–Leibler distance $\frac12\int(f - g)\ln\frac{f}{g}$ between two models
    /// at coherence `rho` (the "Fast noise reduction" paper's Table 2 measure).
    #[pyfunction]
    fn noise_kl(model_a: &str, looks_a: f64, model_b: &str, looks_b: f64, rho: f64) -> PyResult<f64> {
        let (a, b) = (noise_model(model_a, looks_a)?, noise_model(model_b, looks_b)?);
        Ok(lib::noise::table::kl_distance(&*a, &*b, rho))
    }

    const PCHIP_DEPRECATED: &str = "PCHIP interpolation is deprecated: its error is ~2e-10 at n = 1024, against ~5e-15 for the Chebyshev default; kept for comparisons";

    fn parse_interpolation(s: &str) -> PyResult<lib::noise::Interpolation> {
        lib::noise::Interpolation::parse(s).ok_or_else(|| PyValueError::new_err(format!("interpolation must be \"chebyshev\" or \"pchip\", got {s:?}")))
    }

    fn warn(py: Python<'_>, kind: Bound<'_, pyo3::types::PyType>, msg: &str) -> PyResult<()> {
        let msg = std::ffi::CString::new(msg).unwrap();
        PyErr::warn(py, &kind, &msg, 1)
    }

    /// $\psi_\xi(\vert\rho\vert)$ and $\sigma_v^2(\vert\rho\vert)$ tables for one model, $L$ and $\xi$
    /// (`lib::noise::NoiseTable`). `normalized=True` divides $\sigma_v^2$ by $\xi$ (variance of
    /// the truncated distribution); the default is the papers' printed formula.
    ///
    /// `interpolation="chebyshev"` (default): adaptive piecewise Chebyshev, as accurate as the
    /// direct solve (about 5e-15 relative). `"pchip"` is **deprecated** (error about 2e-10 with
    /// `table_size=1024`, the default for it) and emits a `DeprecationWarning`; `table_size` only
    /// applies to it.
    #[pyclass(name = "NoiseTable", frozen)]
    struct PyNoiseTable {
        inner: lib::noise::NoiseTable,
    }

    #[pymethods]
    impl PyNoiseTable {
        #[new]
        #[pyo3(signature = (model = "lee", looks = 8.0, xi = 0.9, normalized = false, interpolation = "chebyshev", table_size = None))]
        fn new(py: Python<'_>, model: &str, looks: f64, xi: f64, normalized: bool, interpolation: &str, table_size: Option<usize>) -> PyResult<Self> {
            if !(xi > 0.0 && xi <= 1.0) {
                return Err(PyValueError::new_err(format!("xi must be in (0, 1], got {xi}")));
            }
            let interp = parse_interpolation(interpolation)?;
            let m = noise_model(model, looks)?;
            let inner = match interp {
                lib::noise::Interpolation::Chebyshev => {
                    if table_size.is_some() {
                        warn(py, pyo3::exceptions::PyUserWarning::type_object(py), "table_size is ignored: it sets the grid of the deprecated PCHIP table")?;
                    }
                    py.detach(|| lib::noise::NoiseTable::build(&*m, xi, normalized))
                }
                lib::noise::Interpolation::Pchip => {
                    warn(py, pyo3::exceptions::PyDeprecationWarning::type_object(py), PCHIP_DEPRECATED)?;
                    let n = table_size.unwrap_or(lib::noise::NoiseTable::DEFAULT_N);
                    if n < 2 {
                        return Err(PyValueError::new_err(format!("table_size must be at least 2, got {n}")));
                    }
                    #[allow(deprecated)]
                    py.detach(|| lib::noise::NoiseTable::build_with(&*m, xi, normalized, n))
                }
            };
            Ok(Self { inner })
        }

        /// `"chebyshev"` or `"pchip"`.
        #[getter]
        fn interpolation(&self) -> &'static str { self.inner.interpolation().name() }

        /// Pieces of the table: Chebyshev intervals or PCHIP grid intervals.
        #[getter]
        fn intervals(&self) -> usize { self.inner.intervals() }

        /// $\psi_\xi$ at each coherence of `rho` (any shape).
        fn psi_xi<'py>(&self, py: Python<'py>, rho: numpy::PyReadonlyArrayDyn<f64>) -> Bound<'py, numpy::PyArrayDyn<f64>> {
            rho.as_array().mapv(|r| self.inner.psi_xi(r)).into_pyarray(py)
        }

        /// $\sigma_v^2$ at each coherence of `rho` (any shape).
        fn sigma_v2<'py>(&self, py: Python<'py>, rho: numpy::PyReadonlyArrayDyn<f64>) -> Bound<'py, numpy::PyArrayDyn<f64>> {
            rho.as_array().mapv(|r| self.inner.sigma_v2(r)).into_pyarray(py)
        }

        /// The coherences where the table changes piece (PCHIP nodes, or Chebyshev interval ends).
        #[getter]
        fn rho_grid(&self) -> Vec<f64> { self.inner.rho_grid() }

        fn __repr__(&self) -> String {
            format!(
                "NoiseTable({}, xi={}, normalized={}, interpolation={:?}, intervals={})",
                self.inner.name(),
                self.inner.xi(),
                self.inner.normalized(),
                self.inner.interpolation().name(),
                self.inner.intervals()
            )
        }
    }

    /// Noise statistics $\psi\_\xi(\vert\rho\vert)$ and $\sigma\_v^2(\vert\rho\vert)$ for the sigma range and the MMSE
    /// (`lib::noise::NoiseConfig`).
    ///
    /// * `distribution`: `"lee"` (default, recommended; any real $L$) or `"gierull"` (integer
    ///   $L \ge 2$, non-integer $L$ rounded; **not recommended**, emits a `UserWarning`);
    /// * `lookup`: `True` (default) uses a table (about 40 ns per query); `False` computes every
    ///   query directly (root search + integrals, about 160 µs each) as the reference;
    /// * `interpolation`: `"chebyshev"` (default): adaptive piecewise Chebyshev, equal to the direct
    ///   solve to its rounding level (about 5e-15 relative for $L \le 128$), built in 5–45 ms, or read
    ///   from the embedded tables for Lee, $\xi = 0.9$ and common $L$ (1–32, 36, 40, 45, 48, 50, 60, 64,
    ///   80, 90, 100, 120, 128). `"pchip"`: **deprecated** (emits a `DeprecationWarning`), kept for
    ///   comparisons;
    /// * `table_size`: grid intervals $n$ of a PCHIP table (ignored, with a warning, for Chebyshev).
    ///   `None` (default) picks per platform: 1024 (error $\le 2.1 \cdot 10^{-10}$ rad) for the CPU and
    ///   the double-$f\_{32}$ GPU, 256 (error $\le 5.5 \cdot 10^{-8}$ rad) when `lee2020_filter` runs on
    ///   the GPU in $f\_{32}$. The error falls as $n^{-4}$;
    /// * `xi`: sigma-range proportion (0.9); `normalized`: divide $\sigma\_v^2$ by $\xi$.
    ///
    /// The tables are built on first use (once per size) and then reused.
    #[pyclass(name = "NoiseStats", frozen)]
    struct PyNoiseStats {
        cfg: lib::noise::NoiseConfig,
        /// The default table (CPU, double-$f\_{32}$ GPU) and the one for the $f\_{32}$ GPU.
        full: std::sync::OnceLock<lib::noise::NoiseStats>,
        gpu_f32: std::sync::OnceLock<lib::noise::NoiseStats>,
    }

    impl PyNoiseStats {
        /// The statistics for the target: `gpu_f32` when they feed the $f\_{32}$ GPU.
        fn stats(&self, gpu_f32: bool) -> &lib::noise::NoiseStats {
            // only a PCHIP table depends on the target
            if gpu_f32 && self.cfg.lookup && self.cfg.table_size.is_none() && self.cfg.interpolation == lib::noise::Interpolation::Pchip {
                self.gpu_f32.get_or_init(|| self.cfg.build_for(true))
            } else {
                self.full.get_or_init(|| self.cfg.build())
            }
        }
    }

    #[pymethods]
    impl PyNoiseStats {
        #[new]
        #[pyo3(signature = (looks, distribution = "lee", lookup = true, xi = 0.9, normalized = false, table_size = None, interpolation = "chebyshev"))]
        #[allow(clippy::too_many_arguments)]
        fn new(py: Python<'_>, looks: f64, distribution: &str, lookup: bool, xi: f64, normalized: bool, table_size: Option<usize>, interpolation: &str) -> PyResult<Self> {
            use lib::noise::{Distribution, NoiseConfig};
            let d = match distribution {
                "lee" => Distribution::Lee,
                "gierull" => Distribution::Gierull,
                _ => return Err(PyValueError::new_err(format!("distribution must be \"lee\" or \"gierull\", got {distribution:?}"))),
            };
            if !(looks > 0.0 && looks.is_finite()) {
                return Err(PyValueError::new_err(format!("looks must be > 0, got {looks}")));
            }
            if !(xi > 0.0 && xi <= 1.0) {
                return Err(PyValueError::new_err(format!("xi must be in (0, 1], got {xi}")));
            }
            let mut cfg = NoiseConfig::new(looks).distribution(d).lookup(lookup).xi(xi).normalized(normalized).interpolation(parse_interpolation(interpolation)?);
            if let Some(n) = table_size {
                if n < 2 {
                    return Err(PyValueError::new_err(format!("table_size must be at least 2, got {n}")));
                }
                cfg = cfg.table_size(n);
            }
            for w in cfg.warnings() {
                let kind = if w.starts_with("PCHIP interpolation is deprecated") {
                    pyo3::exceptions::PyDeprecationWarning::type_object(py)
                } else {
                    pyo3::exceptions::PyUserWarning::type_object(py)
                };
                warn(py, kind, &w)?;
            }
            Ok(Self { cfg, full: Default::default(), gpu_f32: Default::default() })
        }

        /// $\psi\_\xi$ at each coherence of `rho` (any shape).
        fn psi_xi<'py>(&self, py: Python<'py>, rho: numpy::PyReadonlyArrayDyn<f64>) -> Bound<'py, numpy::PyArrayDyn<f64>> {
            let r = rho.as_array().to_owned();
            py.detach(|| r.mapv(|x| self.stats(false).psi_xi(x))).into_pyarray(py)
        }

        /// $\sigma\_v^2$ at each coherence of `rho` (any shape).
        fn sigma_v2<'py>(&self, py: Python<'py>, rho: numpy::PyReadonlyArrayDyn<f64>) -> Bound<'py, numpy::PyArrayDyn<f64>> {
            let r = rho.as_array().to_owned();
            py.detach(|| r.mapv(|x| self.stats(false).sigma_v2(x))).into_pyarray(py)
        }

        /// The PCHIP table size set (`None`: per platform, 1024 or 256).
        #[getter]
        fn table_size(&self) -> Option<usize> { self.cfg.table_size }
        /// `"chebyshev"` or `"pchip"`.
        #[getter]
        fn interpolation(&self) -> &'static str { self.cfg.interpolation.name() }
        #[getter]
        fn distribution(&self) -> &'static str {
            match self.cfg.distribution { lib::noise::Distribution::Lee => "lee", lib::noise::Distribution::Gierull => "gierull" }
        }
        #[getter]
        fn lookup(&self) -> bool { self.cfg.lookup }
        #[getter]
        fn looks(&self) -> f64 { self.cfg.looks }
        /// The $L$ the model uses ($\operatorname{round}(L)$ for Gierull).
        #[getter]
        fn effective_looks(&self) -> f64 { self.cfg.effective_looks() }
        #[getter]
        fn xi(&self) -> f64 { self.cfg.xi }
        #[getter]
        fn normalized(&self) -> bool { self.cfg.normalized }

        fn __repr__(&self) -> String {
            let c = &self.cfg;
            let n = c.table_size.map_or("None".to_string(), |n| n.to_string());
            format!("NoiseStats(looks={}, distribution={:?}, lookup={}, xi={}, normalized={}, table_size={n}, interpolation={:?})",
                c.looks, self.distribution(), c.lookup, c.xi, c.normalized, c.interpolation.name())
        }
    }

    /// The full refined InSAR filter of Lee et al. (2020) (`lib::lee2020_filter`, or
    /// `lib::gpu::lee2020_filter_gpu` with `device="gpu"`):
    /// centre revision, window selection (coarse step, IDW, directional vs. $\Omega$), sigma range
    /// and MMSE (eqs. 3–7).
    ///
    /// * `z`: complex interferogram (`complex64`), shape $(R, C)$;
    /// * `noise`: a `NoiseStats` (number of looks, distribution, $\xi$); build it once and reuse it;
    /// * `coherence`: optional $\vert\rho\vert$ raster of shape $(R, C)$; `None` uses the
    ///   homogeneity $\vert\langle e^{j\psi}\rangle\vert$ of the chosen window;
    /// * `size`, `model`, `idw`: the windows, as in `sar_filter` (default vieira 9×9);
    /// * `width`: strip width $w$ of the MMSE stage (vieira, sizes 9 and 11). `None` (default):
    ///   **adaptive**, chosen per pixel from the noise limit $\psi\_\xi$ and the local fringe rate
    ///   (`fringe_rate`) by a table calibrated on simulations (`adaptive_width.md`); a number from
    ///   `MaskList.supported_widths(size)` fixes it (manual; `3.0` is the earlier fixed default).
    ///   The window selection always uses the $w = 3$ strips. Other sizes: $w = 3$ only. Not for
    ///   `model="lee"`;
    /// * `with_width`: also return the width used per pixel ($0$ where $\Omega$ was averaged);
    /// * `revise`: side $K$ of the centre revision (3, 5, 7, 9 or 11, at most `size`), `None` to
    ///   skip it; `trim`: its trim $t$ (default $\lfloor K^2/4 \rfloor$);
    /// * `centre`: the phase eq. 6 filters, `"revised"` (default: the revised centre $\tilde\psi\_c$,
    ///   lower error in every validation case at the cost of one 3×3 pass) or `"observed"`
    ///   (Lee 2020's $\psi\_z$ as printed);
    /// * `variant`: anchor / sigma-range centre / local mean (`lib::model::mmse::MmseVariant`):
    ///   `"complex"` (default: around $\varphi\_0$, the phase of the 3×3 complex average, mean = phase
    ///   of the phasor sum), `"anchor"` (around $\varphi\_0$, linear mean), `"literal"` (unwrap around
    ///   $\varphi\_0$, range around the revised centre as Lee 2020 prints it) or `"centre"` (everything
    ///   around the revised centre);
    /// * `device`: `"gpu"` (default), the native WGSL kernel from $z$ to $\hat\psi\_x$, falling back to
    ///   `"cpu"` with a `RuntimeWarning` when no GPU is available; or `"cpu"` (rayon) / `"single"`,
    ///   identical results in $f\_{64}$;
    /// * `precision`: the GPU's arithmetic (`lib::gpu::GpuPrecision`; ignored on the CPU).
    ///   `None` (default) = `"df64"`: double-$f\_{32}$ everywhere, phase within $\approx 10^{-13}$ rad
    ///   of the CPU (median $3 \cdot 10^{-15}$), about 4× faster than `"cpu"` at 2048²;
    ///   `"df64-sums"`: double-$f\_{32}$ sums and result, $f\_{32}$ per-point angles (median
    ///   $2 \cdot 10^{-8}$); `"f32"`: about 3× faster than `"df64"`, median $7 \cdot 10^{-8}$ rad, a centre
    ///   may differ more where a near-tie flips. Where double-$f\_{32}$ fails its self-test on the
    ///   device, the default runs in `"f32"` with a `RuntimeWarning` and an explicit `"df64"` /
    ///   `"df64-sums"` raises `RuntimeError`. Timings per device: `precision.md`;
    /// * `same`: pad symmetrically first so the output is $(R, C)$.
    ///
    /// Returns `(phase, b, rho, count)`: $\hat\psi\_x \in (-\pi, \pi]$, the MMSE weight $b$, the
    /// $\vert\rho\vert$ used and the number of window pixels in the sigma range, each of shape
    /// $(R - 2e, C - 2e)$ (or $(R, C)$ with `same=True`).
    #[pyfunction]
    #[pyo3(signature = (z, noise, coherence = None, size = None, model = "vieira", idw = None, revise = Some(3), trim = None, centre = "revised", variant = "complex", device = "gpu", same = false, width = None, with_width = false, precision = None))]
    #[allow(clippy::too_many_arguments)]
    fn lee2020_filter<'py>(
        py: Python<'py>,
        z: PyReadonlyArray2<Complex32>,
        noise: PyRef<'py, PyNoiseStats>,
        coherence: Option<PyReadonlyArray2<f64>>,
        size: Option<usize>,
        model: &str,
        idw: Option<&str>,
        revise: Option<usize>,
        trim: Option<usize>,
        centre: &str,
        variant: &str,
        device: &str,
        same: bool,
        width: Option<f64>,
        with_width: bool,
        precision: Option<&str>,
    ) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
        use lib::model::mmse::{CentreValue, MmseVariant};
        let variant = match variant {
            "complex" => MmseVariant::Complex,
            "anchor" => MmseVariant::Anchor,
            "literal" => MmseVariant::Literal,
            "centre" => MmseVariant::Centre,
            o => return Err(PyValueError::new_err(format!("variant must be \"complex\", \"anchor\", \"literal\" or \"centre\", got {o:?}"))),
        };
        let idw = parse_idw(idw)?;
        let f = window_set(model, size, width)?;
        if !["gpu", "cpu", "single"].contains(&device) {
            return Err(PyValueError::new_err(format!("device must be \"gpu\", \"cpu\" or \"single\" for lee2020_filter, got {device:?}")));
        }
        let centre = match centre {
            "observed" => CentreValue::Observed,
            "revised" => CentreValue::Revised,
            o => return Err(PyValueError::new_err(format!("centre must be \"observed\" or \"revised\", got {o:?}"))),
        };
        if let Some(k) = revise {
            if !REVISE_SIZES.contains(&k) || k > f.side() {
                return Err(PyValueError::new_err(format!("revise must be one of {REVISE_SIZES:?} and at most size={}, or None; got {k}", f.side())));
            }
            if let Some(t) = trim && 2 * t >= k * k {
                return Err(PyValueError::new_err(format!("trim {t} leaves no value of {}", k * k)));
            }
        }
        let (rows, cols) = { let s = z.shape(); (s[0], s[1]) };
        let data = contiguous(&z)?;
        let coh = match &coherence {
            Some(c) => {
                if c.shape() != [rows, cols] {
                    return Err(PyValueError::new_err(format!("coherence must have the shape of z {:?}, got {:?}", (rows, cols), c.shape())));
                }
                Some(contiguous(c)?)
            }
            None => None,
        };
        let opts = lib::FilterOptions { revise, trim, centre, variant };
        let noise: &PyNoiseStats = &noise; // Sync, unlike the PyRef
        let requested = parse_precision(precision)?;
        // the GPU's effective precision (before the worker thread: it may warn)
        #[cfg(feature = "gpu")]
        let prec = match gpu_kernel() {
            Some(g) if device == "gpu" => Some(gpu_precision(py, g, requested, "lee2020_filter")?),
            _ => None,
        };
        #[cfg(not(feature = "gpu"))]
        let _ = requested;
        let (pz, pc);
        let (data, coh, rows, cols) = if same {
            let e = f.side() / 2;
            let (v, r, c) = lib::pad_symmetric(data, rows, cols, e);
            pz = v;
            pc = coh.map(|c| lib::pad_symmetric(c, rows, cols, e).0);
            (&pz[..], pc.as_deref(), r, c)
        } else {
            (data, coh, rows, cols)
        };
        let cancel = AtomicBool::new(false);
        // "gpu": the native kernel, falling back to "cpu" (with a RuntimeWarning) when the module
        // was built without `gpu`, no adapter works, or the kernel panics
        let (r, why) = interruptible(py, &cancel, || {
            use std::panic::{catch_unwind, AssertUnwindSafe};
            let mut why = None;
            if device == "gpu" {
                match gpu_kernel() {
                    #[cfg(feature = "gpu")]
                    Some(g) => {
                        let p = prec.unwrap_or_default();
                        // the table for this target: 256 intervals for the f32 GPU unless set
                        let stats = noise.stats(p == lib::gpu::GpuPrecision::F32);
                        match catch_unwind(AssertUnwindSafe(|| f.lee2020_filter_gpu(data, coh, rows, cols, stats, &opts, idw, g, p, &cancel))) {
                            Ok(r) => return (r.map(Res::Gpu), None),
                            Err(_) => why = Some("the gpu kernel failed"),
                        }
                    }
                    #[cfg(not(feature = "gpu"))]
                    Some(_) => {}
                    None => why = Some("gpu unavailable (module built without `gpu`, or no working adapter)"),
                }
            }
            (f.lee2020_filter(data, coh, rows, cols, noise.stats(false), &opts, idw, device != "single", &cancel).map(Res::Cpu), why)
        })?;
        if let Some(why) = why {
            let msg = std::ffi::CString::new(format!("lee2020_filter: {why}; fell back to \"cpu\"")).unwrap();
            PyErr::warn(py, &py.get_type::<pyo3::exceptions::PyRuntimeWarning>(), &msg, 1)?;
        }
        let r = r.map_err(|_| pyo3::exceptions::PyKeyboardInterrupt::new_err("lee2020_filter cancelled"))?;
        let items: Vec<Bound<'py, PyAny>> = match &r {
            Res::Cpu(r) => {
                let mut v = vec![
                    r.mapv(|v| v.phase).into_pyarray(py).into_any(),
                    r.mapv(|v| v.b).into_pyarray(py).into_any(),
                    r.mapv(|v| v.rho).into_pyarray(py).into_any(),
                    r.mapv(|v| v.count).into_pyarray(py).into_any(),
                ];
                if with_width {
                    v.push(r.mapv(|v| v.width).into_pyarray(py).into_any());
                }
                v
            }
            #[cfg(feature = "gpu")]
            Res::Gpu(p) => {
                use rayon::prelude::*;
                // f32 planes widened to the float64 arrays of the CPU path; the phase in df64
                // modes as hi + lo
                let shape = (p.rows, p.cols);
                let wide = |x: &[f32]| Array2::from_shape_vec(shape, x.par_iter().map(|&v| v as f64).collect()).unwrap();
                let mut v = vec![
                    Array2::from_shape_vec(shape, p.phase_f64()).unwrap().into_pyarray(py).into_any(),
                    wide(&p.b).into_pyarray(py).into_any(),
                    wide(&p.rho).into_pyarray(py).into_any(),
                    Array2::from_shape_vec(shape, p.count.clone()).unwrap().into_pyarray(py).into_any(),
                ];
                if with_width {
                    v.push(wide(&p.width).into_pyarray(py).into_any());
                }
                v
            }
        };
        pyo3::types::PyTuple::new(py, items)
    }

    /// Local fringe rate $\hat k$ (rad/px, `lib::model::fringe`): the magnitude of the phase
    /// gradient from the phasor averages of the horizontal and vertical neighbour steps inside the
    /// `size` × `size` window of each centre. Shape $(R - 2e, C - 2e)$; the input of the adaptive
    /// strip width.
    #[pyfunction]
    #[pyo3(signature = (z, size = DEFAULT_SIZE))]
    fn fringe_rate<'py>(py: Python<'py>, z: PyReadonlyArray2<Complex32>, size: usize) -> PyResult<F64Array<'py>> {
        if size < 3 || size % 2 == 0 {
            return Err(PyValueError::new_err(format!("size must be odd and at least 3, got {size}")));
        }
        let (rows, cols) = { let s = z.shape(); (s[0], s[1]) };
        let data = contiguous(&z)?;
        // the same phasors as the filter (lib::phasor), so the values match its strip choice
        let u = Array2::from_shape_vec((rows, cols), data.iter().map(lib::phasor).collect()).unwrap();
        let k = lib::model::fringe::fringe_map(&u.view(), size / 2, true, &AtomicBool::new(false)).unwrap();
        Ok(k.into_pyarray(py))
    }

    /// Sorting algorithms available to `revise_center`.
    const REVISE_SORTERS: [&str; 6] = ["auto", "std", "std_unstable", "insertion", "network", "select"];
    /// Window sides available to `revise_center`.
    const REVISE_SIZES: [usize; 5] = [3, 5, 7, 9, 11];

    /// Revised centre estimate (Lee 2020 / Chao 2012, Sec. II-B): for every centre whose
    /// `size` × `size` window fits, the phases are unwrapped around the centre and sorted; if the
    /// centre falls outside ranks $t+1 \ldots n-t$ it is replaced by their mean. `trim` is $t$
    /// (default $\lfloor n/4 \rfloor$, which is the paper's 2 for 3×3). `sorter` is `"auto"`
    /// (default: the fastest measured, `"network"` for size $\le 7$, `"select"` from 9), `"std"`
    /// (Rust's default sort), `"std_unstable"`, `"insertion"`, `"network"` (Batcher sorting network)
    /// or `"select"` (two quickselects). Returns `(psi_revised, revised_mask)`
    /// of shape $(R - 2r, C - 2r)$, $r = \lfloor size/2 \rfloor$.
    #[pyfunction]
    #[pyo3(signature = (psi, size = 3, sorter = "auto", trim = None, parallel = false))]
    fn revise_center<'py>(
        py: Python<'py>,
        psi: PyReadonlyArray2<f64>,
        size: usize,
        sorter: &str,
        trim: Option<usize>,
        parallel: bool,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<bool>>)> {
        use lib::model::lee::revise::*;
        if !REVISE_SIZES.contains(&size) {
            return Err(PyValueError::new_err(format!("size must be one of {REVISE_SIZES:?}, got {size}")));
        }
        if !REVISE_SORTERS.contains(&sorter) {
            return Err(PyValueError::new_err(format!("sorter must be one of {REVISE_SORTERS:?}, got {sorter:?}")));
        }
        if let Some(t) = trim && 2 * t >= size * size {
            return Err(PyValueError::new_err(format!("trim {t} leaves no value of {}", size * size)));
        }
        let view = psi.as_array();
        let sorter = if sorter == "auto" { if size <= 7 { "network" } else { "select" } } else { sorter };
        macro_rules! go {
            ($k:literal, $n:literal, $s:ty) => {
                if parallel { revise_par::<$k, $n, $s>(view, trim) } else { revise_all::<$k, $n, $s>(view, trim) }
            };
        }
        macro_rules! by_sorter {
            ($k:literal, $n:literal) => {
                match sorter {
                    "std" => go!($k, $n, StdSort),
                    "std_unstable" => go!($k, $n, StdUnstable),
                    "insertion" => go!($k, $n, Insertion),
                    "network" => go!($k, $n, Network),
                    _ => go!($k, $n, Select),
                }
            };
        }
        let (v, m) = py.detach(|| match size {
            3 => by_sorter!(3, 9),
            5 => by_sorter!(5, 25),
            7 => by_sorter!(7, 49),
            9 => by_sorter!(9, 81),
            _ => by_sorter!(11, 121),
        });
        Ok((v.into_pyarray(py), m.into_pyarray(py)))
    }

    /// Devices `sar_filter` can use right now, in fallback order.
    #[pyfunction]
    fn available_devices() -> Vec<&'static str> {
        DEVICES
            .into_iter()
            .filter(|d| match *d {
                "gpu" => gpu_kernel().is_some(),
                _ => true,
            })
            .collect()
    }
}


