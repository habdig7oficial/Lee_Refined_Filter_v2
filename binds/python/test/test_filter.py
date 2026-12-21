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
    out = filter.sar_filter(image(rows, cols), size=size)
    sector, initial, pre_mag, refined, window, magnitude = out
    # Only centres $i \in [e, C - e)$, $j \in [e, R - e)$ are visited.
    assert len(out) == 6
    assert all(a.shape == (rows - 2 * e, cols - 2 * e) for a in out)
    assert ((0 <= sector) & (sector < 4)).all()
    for mag in (pre_mag, magnitude):
        assert ((0 <= mag) & (mag <= 1 + 1e-9)).all()
    # the refined window is a direction; the filtering window is it or $\Omega$
    m = filter.MaskList(size)
    assert ((0 <= refined) & (refined < m.num_windows())).all()
    assert ((window == refined) | (window == m.omni)).all()


def test_sar_filter_matches_narrow_down():
    size, e = 11, 5
    z = image(20, 17)
    m = filter.MaskList(size)
    ez = np.exp(1j * np.angle(z).astype(np.float32)).astype(np.complex64).astype(np.complex128)
    sector, window, magnitude, refined, chosen, homog = filter.sar_filter(z, size=size)
    for r in range(sector.shape[0]):
        for c in range(sector.shape[1]):
            s, w, mag = m.narrow_down(ez, c + e, r + e)  # (column i, row j)
            assert (sector[r, c], window[r, c]) == (s, w)
            assert abs(magnitude[r, c] - mag) < 1e-6
            # $h = \vert \langle e^{j\psi} \rangle \vert$ over the chosen window, and $\Omega$ only when it is
            # more homogeneous than the directional window
            h = lambda q: abs(np.mean([ez[r + e + dy, c + e + dx] for dx, dy in m.window(q)]))
            assert abs(homog[r, c] - h(chosen[r, c])) < 1e-5  # gpu: f32
            q = refined[r, c]
            if chosen[r, c] == m.omni:
                assert h(m.omni) > h(q) - 1e-5
            else:
                assert chosen[r, c] == q and h(q) >= h(m.omni) - 1e-5


def test_omni_window_and_mean_at():
    m = filter.MaskList(11)
    assert m.omni == m.num_windows() == 20
    assert sorted(m.window(m.omni)) == sorted((x, y) for x in range(-2, 3) for y in range(-2, 3))
    assert m.len(m.omni) == 25
    img = np.arange(15 * 13, dtype=np.float64).reshape(15, 13)
    for q in (0, 7, m.omni):
        want = np.mean([img[6 + dy, 6 + dx] for dx, dy in m.window(q)])
        assert abs(m.mean_at(q, img, 6, 6) - want) < 1e-9
    with pytest.raises(IndexError):
        m.mean_at(0, img, 4, 6)  # window leaves the image
    with pytest.raises(IndexError):
        m.window(m.omni + 1)


def test_sar_filter_padded_keeps_shape():
    z = image(30, 40)
    e = 9 // 2  # default window: vieira 9x9
    sector, *_ = filter.sar_filter(np.pad(z, e, mode="symmetric"))
    assert sector.shape == z.shape
    assert filter.MaskList(11).sar_filter(z)[0].shape == (30 - 10, 40 - 10)
    assert filter.MaskList().size == 9


@pytest.mark.parametrize("p", [0, 1, 5, 13])
def test_pad_symmetric_matches_numpy(p):
    z = image(7, 9)
    np.testing.assert_array_equal(filter.pad_symmetric(z, p), np.pad(z, p, mode="symmetric"))


@pytest.mark.parametrize("device", ["single", "cpu"])
@pytest.mark.parametrize("size", [9, 11])
def test_same_equals_explicit_padding(device, size):
    z = image(25, 31, seed=size)
    got = filter.sar_filter(z, size=size, device=device, same=True)
    want = filter.sar_filter(np.pad(z, size // 2, mode="symmetric"), size=size, device=device)
    assert got[0].shape == z.shape
    for a, b in zip(got, want):
        np.testing.assert_array_equal(a, b)


def test_refinement_interpolates_where_sectors_mix():
    """The IDW only averages the 4 coarse directions, so where the coarse map is uniform it
    keeps q0 (a doubled-angle mean of identical directions is that direction), and between
    sectors it produces intermediate windows. On circular fringes every direction occurs, so
    the refined map uses more than the 4 coarse windows."""
    m = filter.MaskList(11)
    y, x = np.mgrid[0:120, 0:120]
    z = np.exp(1j * 0.03 * ((x - 60.0) ** 2 + (y - 60.0) ** 2)).astype(np.complex64)
    _, initial, _, refined, _, _ = filter.sar_filter(z, device="single")
    assert len(np.unique(initial)) <= 4
    assert len(np.unique(refined)) > 4
    # a uniform coarse map is left unchanged
    theta = m.angle(6)
    z = np.exp(1j * 0.25 * (x * np.sin(theta) - y * np.cos(theta))).astype(np.complex64)
    _, initial, _, refined, _, _ = filter.sar_filter(z, device="single")
    if len(np.unique(initial)) == 1:
        np.testing.assert_array_equal(refined, initial)


def test_sar_filter_small_and_invalid():
    assert filter.sar_filter(image(5, 5), size=11)[0].shape == (0, 0)
    with pytest.raises(ValueError):
        filter.sar_filter(image(20, 20), size=4)
    with pytest.raises(ValueError):
        filter.sar_filter(image(20, 20)[:, ::2])  # not C-contiguous


@pytest.mark.parametrize("size", [9, 11])
@pytest.mark.parametrize("block", [(1, 1), (5, 7), (32, 64), (1000, 1000)])
def test_sar_filter_cpu_matches_single(size, block):
    z = image(57, 83, seed=size)
    seq = filter.sar_filter(z, size=size, device="single")
    par = filter.sar_filter(z, size=size, device="cpu", block=block)
    for a, b in zip(seq, par):
        np.testing.assert_array_equal(a, b)  # bit-identical
    for a, b in zip(seq, filter.MaskList(size).sar_filter(z, device="cpu")):
        np.testing.assert_array_equal(a, b)


@pytest.mark.skipif("gpu" not in filter.available_devices(), reason="no GPU")
@pytest.mark.parametrize("size", [9, 11])
@pytest.mark.parametrize("device", ["gpu", "burn"])
def test_sar_filter_gpu_default_matches_single(size, device):
    # smooth fringes + noise: no exact ties between sectors
    y, x = np.mgrid[0:60, 0:70]
    rng = np.random.default_rng(size)
    z = np.exp(1j * (0.8 * x - 0.3 * y + 0.4 * rng.standard_normal(x.shape))).astype(np.complex64)
    s1, w1, m1, r1, q1, h1 = filter.sar_filter(z, size=size, device="single")
    sg, wg, mg, rg, qg, hg = filter.sar_filter(z, size=size, device=device)
    np.testing.assert_allclose(mg, m1, atol=1e-5)
    same = sg == s1
    assert same.mean() >= 0.99
    np.testing.assert_array_equal(wg[same], w1[same])
    # refinement and window selection: equal except near-ties (checked rigorously in Rust)
    assert (rg == r1)[same].mean() >= 0.98
    same = same & (rg == r1) & (qg == q1)
    assert same.mean() >= 0.98
    np.testing.assert_allclose(hg[same], h1[same], atol=1e-5)


def test_sar_filter_devices():
    assert filter.available_devices()[-2:] == ["cpu", "single"]
    with pytest.raises(ValueError):
        filter.sar_filter(image(20, 20), device="tpu")


@pytest.mark.parametrize("device", ["single", "cpu"])
def test_sar_filter_ctrl_c(device):
    """SIGINT while Rust runs raises KeyboardInterrupt promptly instead of waiting."""
    import os, signal, threading, time
    z = image(3000, 3000)
    threading.Timer(0.3, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
    t = time.perf_counter()
    with pytest.raises(KeyboardInterrupt):
        filter.sar_filter(z, device=device)
    assert time.perf_counter() - t < 2.0
    # still usable afterwards
    assert filter.sar_filter(image(20, 20), device=device)[0].shape == (12, 12)  # default 9x9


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
