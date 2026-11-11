pub mod interferogram {
    use num_complex::Complex;
    use num_traits::float::Float;

    /// Generates the image Phase of a specific channel (see HH HV VV)
    ///
    /// For now use it just to visualization 
    /// $\gamma \(kx,ky\)$ or $\psi$
    pub fn gen_phase<T: Float>(arr: &[Complex<T>], cols: usize) -> Vec<Vec<T>> {
        arr
            .chunks(cols)
            .map(|row|
                row.iter().map(|x| x.arg()).collect()
            ).collect()
    }
}
