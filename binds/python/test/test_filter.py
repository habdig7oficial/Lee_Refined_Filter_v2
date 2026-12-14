"""Binding tests: `python -m pytest binds/python/test/test_filter.py` (or run the file directly).

Parallel cases need the module built with `--features burn` (CPU) or `--features gpu`.
"""
import numpy as np
import pytest

import filter


def image(rows, cols, seed=0):
    """Random $z \\in \\mathbb{C}^{R \\times C}$ (complex64) plus the special point $z = 0$."""
    rng = np.random.default_rng(seed)
    z = (rng.standard_normal((rows, cols)) + 1j * rng.standard_normal((rows, cols))).astype(np.complex64)
    z[0, 0] = 0
    return z


def has_parallel():
    try:
        filter.interferogram.gen_phase(image(1, 1), parallel=True)
        return True
    except ValueError:
        return False


@pytest.mark.parametrize("size", filter.MaskList.supported_sizes())
def test_sar_filter_shape_and_bounds(size):
    e = size // 2
    rows, cols = 3 * size, 2 * size + 3
    sector, window, magnitude = filter.sar_filter(image(rows, cols), size=size)
    # Only centres $i \in [e, C - e)$, $j \in [e, R - e)$ are visited.
    assert sector.shape == window.shape == magnitude.shape == (rows - 2 * e, cols - 2 * e)
    assert ((0 <= sector) & (sector < 4)).all()
    assert ((0 <= magnitude) & (magnitude <= 1 + 1e-9)).all()


def test_sar_filter_matches_narrow_down():
    size, e = 11, 5
    z = image(20, 17)
    m = filter.MaskList(size)
    ez = np.exp(1j * np.angle(z).astype(np.float32)).astype(np.complex64).astype(np.complex128)
    sector, window, magnitude = filter.sar_filter(z, size=size)
    for r in range(sector.shape[0]):
        for c in range(sector.shape[1]):
            s, w, mag = m.narrow_down(ez, c + e, r + e)  # (column i, row j)
            assert (sector[r, c], window[r, c]) == (s, w)
            assert abs(magnitude[r, c] - mag) < 1e-6


def test_sar_filter_padded_keeps_shape():
    z = image(30, 40)
    e = 11 // 2
    sector, _, _ = filter.sar_filter(np.pad(z, e, mode="symmetric"))
    assert sector.shape == z.shape
    assert filter.MaskList(9).sar_filter(z)[0].shape == (30 - 8, 40 - 8)


def test_sar_filter_small_and_invalid():
    assert filter.sar_filter(image(5, 5), size=11)[0].shape == (0, 0)
    with pytest.raises(ValueError):
        filter.sar_filter(image(20, 20), size=4)
    with pytest.raises(ValueError):
        filter.sar_filter(image(20, 20)[:, ::2])  # not C-contiguous


@pytest.mark.skipif(not has_parallel(), reason="built without the `burn` feature")
def test_parallel_matches_sequential():
    z = image(64, 48)
    seq = filter.interferogram.gen_phase(z)
    par = filter.interferogram.gen_phase(z, parallel=True)
    np.testing.assert_allclose(np.exp(1j * seq), np.exp(1j * par), atol=1e-5)  # mod $2\pi$
    assert par[0, 0] == 0  # $\arg 0 = 0$, not NaN

    seq = filter.e_pow_phase(seq)
    par = filter.e_pow_phase(par, parallel=True)
    np.testing.assert_allclose(seq, par, atol=1e-5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
