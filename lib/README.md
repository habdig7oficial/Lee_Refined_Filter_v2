# insar-phase-filter

The refined Lee InSAR phase filter (Lee et al., 2020) in Rust. It filters the wrapped phase of a
complex interferogram:

1. **Revision:** a singular centre pixel is revised from its 3×3 neighbourhood.
2. **Window selection:** the fringe direction is estimated, and a directional window (or the
   omnidirectional one) is chosen.
3. **Sigma range:** only the window's pixels within the noise range of the centre are kept.
4. **MMSE estimate:** a minimum-mean-square-error estimate of the phase, with the noise statistics
   of the Lee (1994) multilook phase distribution.

It runs on all CPU cores (rayon) or on the GPU (feature `gpu`: wgpu, so Metal / Vulkan / DX12
natively and WebGPU on wasm). The defaults are vieira's 9×9 windows with an adaptive MMSE
strip width. The paper's windows (`model::lee::LEE2020`) and fixed widths are available too.

```toml
[dependencies]
insar-phase-filter = { version = "0.1", features = ["gpu"] }
```

```rust
use insar_phase_filter::{FilterOptions, lee2020_filter_par, noise::NoiseConfig};
use insar_phase_filter::model::vieira::ADAPTIVE9;
use num_complex::Complex;

let (rows, cols) = (512, 512);
let z: Vec<Complex<f32>> = vec![Complex::new(1.0, 0.0); rows * cols]; // your interferogram, row-major
let noise = NoiseConfig::new(30.0).build();          // number of looks L
let out = lee2020_filter_par(&ADAPTIVE9, &z, None, rows, cols, &noise, &FilterOptions::default());
// out: Array2<Filtered> of the (rows - 8) x (cols - 8) interior centres: phase, b, rho, count, width

// on the GPU (feature "gpu"):
// let gpu = insar_phase_filter::gpu::Gpu::new().unwrap();
// let out = insar_phase_filter::gpu::lee2020_filter_gpu(&ADAPTIVE9, &z, None, rows, cols, &noise, &FilterOptions::default(), &gpu);
```

`None` uses the local coherence estimate. Pass `Some(&coherence)` (row-major `f64`) to use a
coherence raster instead.

## Speed

Apple M3 Pro, adaptive 9×9, coherence raster, phase only:

| interferogram | size | GPU | CPU (rayon) |
|---|---|---|---|
| Sentinel-1 (COMET-LiCSAR, Alps), 2048² crop | 4.2 Mpx | 20 ms | 331 ms |
| NISAR swiss_alps, full | 96 Mpx | 426 ms | |

## Requirements

**Nightly Rust:** the crate uses `generic_const_exprs` and `float_gamma`, so it builds only with
a nightly toolchain (`rustup toolchain install nightly`).

## Bindings

- **Python:** `pip install insar-phase-filter`.
- **JavaScript / WebAssembly:** the `insar-phase-filter-wasm` crate and npm package, with CPU
  (one thread or Web Workers) and WebGPU.

## Documentation

The API documentation describes the method with the paper's equations. It covers the windows,
the IDW refinement, the noise models (Lee 1994 and Gierull 2021), and the sigma range and MMSE
variants.

## License

AGPL-3.0-or-later. You may use, modify and distribute it, including as a network service, as
long as the complete source of your version is made available under the same license.

If the AGPL does not suit your use, you can request a **written permission to use it under the
MIT (Expat) license** from the copyright holder, Mateus Felipe da Silveira Vieira. Such a
permission applies only to whoever receives it; see `LICENSING.md` in the repository.
