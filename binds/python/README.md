# insar-phase-filter

The refined Lee InSAR phase filter (Lee et al., 2020), written in Rust, for NumPy. It filters the
wrapped phase of a complex interferogram:

1. **Window selection:** directional windows chosen from the local fringe direction.
2. **Sigma range:** only pixels within the noise range of the centre are kept.
3. **MMSE estimate:** a minimum-mean-square-error estimate of the phase from those pixels.

It runs on the GPU (Metal / Vulkan / DX12 through wgpu) or on all CPU cores.

```sh
pip install insar-phase-filter
```

```python
import numpy as np
import insar_phase_filter as ipf

z = ...                                   # complex64 interferogram, shape (rows, cols)
coh = ...                                 # optional coherence |rho|, float64, same shape
noise = ipf.NoiseStats(30.0)              # number of looks L of the interferogram

phase, b, rho, count = ipf.lee2020_filter(z, noise, coherence=coh, same=True)
# phase: filtered phase in (-pi, pi]; b: MMSE weight; rho: coherence used; count: pixels kept
```

- **`device`:** `"gpu"` (default, 32-bit floats), `"cpu"` (all cores, 64-bit floats) or `"single"`
  (one thread). Without a usable GPU, `"gpu"` falls back to the CPU with a `RuntimeWarning`.
- **`same`:** with `same=True` the image is padded symmetrically and the output has the input's
  shape. Otherwise it is the interior, (R - 2e) × (C - 2e) with e = ⌊N/2⌋ for an N×N window.
- **Window:** by default vieira's 9×9 windows with an adaptive MMSE strip width. `size=11`,
  `model="lee"` (the paper's windows) and `width=` (a fixed strip width) change it.
- **Noise statistics:** `NoiseStats` uses an f64-accurate Chebyshev table (about 5e-15, the
  same as solving per pixel). Tables for the common L (1–32, 36, …, 128; Lee, ξ = 0.9) are built
  into the library. `interpolation="pchip"` selects the old table: it is deprecated
  (`DeprecationWarning`) and kept for comparisons, and `table_size` applies only to it.
- **Other functions:** `sar_filter` (window selection only), `revise_center`, `noise_pdf`,
  `NoiseTable`, `fringe_rate`, `pad_symmetric`. Each has a docstring.

Speed on an Apple M3 Pro (`device="gpu"`, called from Python, all four outputs):

| interferogram | size | with coherence raster | local coherence |
|---|---|---|---|
| Sentinel-1 (COMET-LiCSAR, Alps) | 2688×3888 | 81 ms | 56 ms |
| NISAR swiss_alps | 9120×10547 | 0.90 s | 0.56 s |

On the same data the multi-threaded CPU is about 16–18× slower than the GPU.

## Building from source

The Rust code needs a **nightly** toolchain (`generic_const_exprs`, `float_gamma`):

```sh
rustup toolchain install nightly
pip install maturin
maturin develop --release        # in binds/python
```

## License

AGPL-3.0-or-later. You may use, modify and distribute it, including as a network service, as
long as the complete source of your version is made available under the same license.

If the AGPL does not suit your use, you can request a **written permission to use it under the
MIT (Expat) license** from the copyright holder, Mateus Felipe da Silveira Vieira. Such a
permission applies only to whoever receives it; see `LICENSING.md` in the repository.
