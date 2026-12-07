#[pyo3::pymodule] 
mod filter {
    use pyo3::prelude::*;
    use numpy::{PyReadonlyArray2, PyArray2, IntoPyArray};
    use num_complex::{Complex32, Complex};

    #[pyo3::pymodule] 
    mod interferogram {
        use super::*;

        /// Rust Complex32 is Python Complex64
        #[pyfunction]
        fn gen_phase<'py>(py: Python<'py>, ptr: PyReadonlyArray2<Complex32>) -> Bound<'py, PyArray2<f32>>{
            let matrix = ptr.as_array();

            let shape = matrix.shape();
            let (rows, cols) = (shape[0], shape[1]);

            let res = lib::interferogram::gen_phase(ptr.as_slice().expect("Acess to memory is not contigounos"), rows, cols);

            res.into_pyarray(py)
        }  
    }

    #[pyfunction]
    fn e_pow_phase<'py>(py: Python<'py>, ptr: PyReadonlyArray2<f32>) -> Bound<'py, PyArray2<Complex<f32>>>{
        let matrix = ptr.as_array();

        let shape = matrix.shape();
        let (_rows, cols) = (shape[0], shape[1]);

       let res = lib::e_pow_phase(ptr.as_slice().expect("Acess to memory is not contigounos"), cols);

        PyArray2::from_vec2(py, &res).unwrap()
    }  

    #[pyfunction]
    fn e_mean_phase<'py>(py: Python<'py>, ptr: PyReadonlyArray2<Complex32>) -> Bound<'py, PyArray2<Complex32>>{
        let matrix = ptr.as_array();

        let shape = matrix.shape();
        let (rows, cols) = (shape[0], shape[1]);

       let res = lib::e_mean_phase::<f32, {lib::model::vieira::window9x9::N}>(ptr.as_slice().expect("Acess to memory is not contigounos"), cols, rows);

        PyArray2::from_vec2(py, &res).unwrap()
    }  

    #[pyfunction]
    fn sar_filter<'py>(py: Python<'py>, ptr: PyReadonlyArray2<Complex32>) {
        let matrix = ptr.as_array();

        let shape = matrix.shape();
        let (rows, cols) = (shape[0], shape[1]);

        let res = lib::interferogram::gen_phase(ptr.as_slice().expect("Acess to memory is not contigounos"), rows, cols);
    
    }  
}


