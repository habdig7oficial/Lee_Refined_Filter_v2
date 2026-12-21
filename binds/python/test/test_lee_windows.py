"""`sar_filter(model="lee", idw=...)` and `filter.LeeWindows`: the windows of Lee et al. (2020)."""
import math

import numpy as np
import pytest

import insar_phase_filter as filter

LEE = filter.LeeWindows()


def fringes(rows, cols, seed, noise=0.4):
    y, x = np.mgrid[0:rows, 0:cols]
    rng = np.random.default_rng(seed)
    return np.exp(1j * (0.8 * x - 0.3 * y + noise * rng.standard_normal(x.shape))).astype(np.complex64)


def test_windows_as_drawn():
    assert (LEE.size, LEE.num_windows, LEE.omni, len(LEE)) == (11, 20, 20, 20)
    assert [len(LEE.pre_window(s)) for s in range(4)] == [41, 39, 41, 39]
    assert [LEE.initial_window(s) for s in range(4)] == [2, 7, 12, 17]
    assert sorted(LEE.window(LEE.omni)) == sorted((x, y) for x in range(-2, 3) for y in range(-2, 3))
    for q in range(20):
        pts = LEE.window(q)
        assert (0, 0) in pts and len(set(pts)) == len(pts) == LEE.len(q)
        assert math.isclose(LEE.angle(q), q * math.pi / 20)
    for s in range(4):
        assert math.isclose(LEE.pre_angle(s), (3 + 8 * s) * math.pi / 32)
    with pytest.raises(IndexError):
        LEE.window(21)
    with pytest.raises(IndexError):
        LEE.pre_window(4)


def test_screen_angles_are_comparable():
    """Lee window q points like vieira window (m - q) mod m: same screen angle."""
    v = filter.MaskList(11)
    for q in range(20):
        assert math.isclose(LEE.screen_angle(q), v.screen_angle((20 - q) % 20), abs_tol=1e-12)


def test_model_argument():
    z = fringes(40, 45, 1)
    a = filter.sar_filter(z, model="lee", device="single")
    b = LEE.sar_filter(z, device="single")
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)
    assert a[0].shape == (30, 35)
    assert set(np.unique(a[1])) <= {2, 7, 12, 17}
    assert a[4].max() <= 20
    with pytest.raises(ValueError):
        filter.sar_filter(z, model="lee", size=9)
    with pytest.raises(ValueError):
        filter.sar_filter(z, model="paper")
    with pytest.raises(ValueError):
        filter.sar_filter(z, idw="half")


def test_cpu_matches_single_both_models_both_idw():
    z = fringes(57, 83, 2, noise=0.9)
    for model in ["vieira", "lee"]:
        for idw in [None, "literal", "doubled"]:
            seq = filter.sar_filter(z, model=model, idw=idw, device="single")
            par = filter.sar_filter(z, model=model, idw=idw, device="cpu", block=(7, 9))
            for a, b in zip(seq, par):
                np.testing.assert_array_equal(a, b)


def test_idw_default_is_the_model_default():
    z = fringes(50, 50, 3, noise=1.2)
    for model, default in [("vieira", "doubled"), ("lee", "literal")]:
        a = filter.sar_filter(z, model=model, device="single")
        b = filter.sar_filter(z, model=model, idw=default, device="single")
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)
    # the coarse step does not depend on the IDW mode
    lit = filter.sar_filter(z, model="lee", idw="literal", device="single")
    dbl = filter.sar_filter(z, model="lee", idw="doubled", device="single")
    for k in range(3):
        np.testing.assert_array_equal(lit[k], dbl[k])


@pytest.mark.skipif("gpu" not in filter.available_devices(), reason="no GPU")
@pytest.mark.parametrize("device", ["gpu"])
@pytest.mark.parametrize("idw", [None, "doubled"])
def test_lee_gpu_matches_single(device, idw):
    z = fringes(60, 70, 4)
    s1, w1, m1, r1, q1, h1 = filter.sar_filter(z, model="lee", idw=idw, device="single")
    sg, wg, mg, rg, qg, hg = filter.sar_filter(z, model="lee", idw=idw, device=device)
    np.testing.assert_allclose(mg, m1, atol=1e-5)
    same = sg == s1
    assert same.mean() >= 0.99
    np.testing.assert_array_equal(wg[same], w1[same])
    assert (rg == r1)[same].mean() >= 0.98
    same = same & (rg == r1) & (qg == q1)
    assert same.mean() >= 0.98
    np.testing.assert_allclose(hg[same], h1[same], atol=1e-5)
