#[pyo3::pymodule] 
mod filter {
    use pyo3::prelude::*;
    use numpy::{ PyReadonlyArray2, PyArray2 };
    use num_complex::Complex32;

    /// Rust Complex32 is Python Complex64
    #[pyfunction]
    fn gen_phase(ptr : PyReadonlyArray2<Complex32>) -> PyResult<f32> {
        let matrix = ptr.as_array();


        let shape = matrix.shape();
        let (rows, cols) = (shape[0], shape[1]);

        //let dest : PyArray2<Complex32> = PyArray2::zero(rows, cols);

        let mut total = 0.0;
        for val in matrix.iter() {
            total += val.re;
        }
        Ok(total)
    }  

    #[pyfunction]
    fn sum_as_string(a: usize, b: usize) -> PyResult<String> {
        Ok((a + b).to_string())
    }
}