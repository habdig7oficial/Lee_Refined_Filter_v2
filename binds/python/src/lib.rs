#[pyo3::pymodule] 
mod filter {
    use pyo3::prelude::*;
    use pyo3::exceptions::{PyIndexError, PyValueError};
    use numpy::{PyReadonlyArray2, PyArray2, IntoPyArray, PyArrayMethods, PyUntypedArrayMethods};
    use num_complex::{Complex32, Complex64, Complex};
    use numpy::ndarray::Array2;
    use lib::{mask_list, model::vieira::{*, geometry::*}};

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
        fn mean_at(&self, q: usize, img: &[f64], width: usize, height: usize, i: usize, j: usize) -> f64;
        fn cck(&self) -> Vec<f64>;
        fn stored_bytes(&self) -> usize;
        /// [`lib::sar_filter`] with this mask set as the window.
        fn sar_filter(&self, arr: &[Complex32], rows: usize, cols: usize) -> Array2<Narrowed>;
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
        fn mean_at(&self, q: usize, img: &[f64], width: usize, height: usize, i: usize, j: usize) -> f64 {
            MaskList::mean_at(self, q, img, width, height, i, j)
        }
        /// Expands the radial table back to the $N \times N$ matrix (row $= \Delta y$).
        fn cck(&self) -> Vec<f64> {
            let e = (N / 2) as i32;
            (-e..=e).flat_map(|dy| (-e..=e).map(move |dx| (dx, dy)))
                .map(|(dx, dy)| MaskList::cck(self, dx, dy))
                .collect()
        }
        fn stored_bytes(&self) -> usize { MaskList::stored_bytes(self) }
        fn sar_filter(&self, arr: &[Complex32], rows: usize, cols: usize) -> Array2<Narrowed> {
            lib::sar_filter(self, arr, rows, cols)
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

    /// Splits [`Narrowed`] results into `(sector, window, magnitude)` NumPy arrays.
    fn narrowed_to_py<'py>(py: Python<'py>, r: Array2<Narrowed>) -> NarrowedArrays<'py> {
        (
            r.mapv(|n| n.sector).into_pyarray(py),
            r.mapv(|n| n.window).into_pyarray(py),
            r.mapv(|n| n.magnitude).into_pyarray(py),
        )
    }

    type NarrowedArrays<'py> = (Bound<'py, PyArray2<usize>>, Bound<'py, PyArray2<usize>>, Bound<'py, PyArray2<f64>>);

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

        /// $\vert S_1(\theta_q) \vert$.
        fn len(&self, q: usize) -> PyResult<usize> { self.check_q(q)?; Ok(self.inner.len(q)) }

        /// Relative offsets $(\Delta x, \Delta y)$ of $S_1(\theta_q)$.
        fn window(&self, q: usize) -> PyResult<Vec<(i32, i32)>> { self.check_q(q)?; Ok(self.inner.window(q)) }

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

        /// Mean of `img` over $S_1(\theta_q)$ centred at column `i`, row `j`
        /// (out-of-image samples skipped).
        fn mean_at(&self, q: usize, img: PyReadonlyArray2<f64>, i: usize, j: usize) -> PyResult<f64> {
            self.check_q(q)?;
            let (h, w) = { let s = img.shape(); (s[0], s[1]) };
            let data = img.as_slice().map_err(|_| PyValueError::new_err("img must be C-contiguous"))?;
            Ok(self.inner.mean_at(q, data, w, h, i, j))
        }

        /// $C_{ck} = \frac{1}{\sqrt{(c_x - k_x)^2 + (c_y - k_y)^2}}$ as an $N \times N$ array.
        fn cck<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
            let n = self.inner.size();
            Ok(numpy::PyArray1::from_vec(py, self.inner.cck()).reshape([n, n])?)
        }

        /// Bytes of point storage kept in memory.
        fn stored_bytes(&self) -> usize { self.inner.stored_bytes() }

        /// [`sar_filter`] with this window; see the module function.
        fn sar_filter<'py>(&self, py: Python<'py>, z: PyReadonlyArray2<Complex32>) -> PyResult<NarrowedArrays<'py>> {
            let (rows, cols) = { let s = z.shape(); (s[0], s[1]) };
            Ok(narrowed_to_py(py, self.inner.sar_filter(contiguous(&z)?, rows, cols)))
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

    /// Coarse direction selection of the refined Lee filter with an $N \times N$ window
    /// (`size` $= N$, odd, in `MaskList.supported_sizes()`).
    ///
    /// With $e = \lfloor N/2 \rfloor$, only the centres whose whole window lies inside the image
    /// are visited: column $i \in [e, C - e)$, row $j \in [e, R - e)$. Returns
    /// `(sector, window, magnitude)`, three arrays of shape $(R - 2e, C - 2e)$ where
    /// `[r, c]` belongs to pixel $(j, i) = (r + e, c + e)$ (empty if the image is smaller than
    /// the window). Pad the input by $e$ (e.g. `numpy.pad(z, e, mode="symmetric")`) to get one
    /// result per original pixel.
    #[pyfunction]
    #[pyo3(signature = (ptr, size = 11))]
    fn sar_filter<'py>(py: Python<'py>, ptr: PyReadonlyArray2<Complex32>, size: usize) -> PyResult<NarrowedArrays<'py>> {
        PyMaskList::new(size)?.sar_filter(py, ptr)
    }
}


