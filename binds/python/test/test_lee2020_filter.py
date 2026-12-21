"""`filter.lee2020_filter`: the full refined filter (revision, window selection, sigma range, MMSE).

The reference below re-implements eqs. 3-7 in NumPy from the public pieces (`sar_filter` for the
chosen window, `revise_center`, `NoiseStats`, the window point lists), so it checks the Rust stage
against the formulas, not against itself.
"""
import numpy as np
import pytest

import filter

NOISE = filter.NoiseStats(4.0)


def image(rows, cols, seed, sigma=0.7):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:rows, 0:cols]
    psi = 0.5 * x - 0.25 * y + sigma * rng.standard_normal((rows, cols))
    amp = 0.5 + rng.random((rows, cols))
    return (amp * np.exp(1j * psi)).astype(np.complex64)


def wrap(x):
    return x - 2 * np.pi * np.round(x / (2 * np.pi))


VARIANTS = ["complex", "anchor", "literal", "centre"]


def reference(z, windows, size, coherence=None, revise=3, centre="revised", variant="complex", **kw):
    psi = np.angle(z).astype(np.float64)
    u = np.exp(1j * psi)
    e = size // 2
    sel = filter.sar_filter(z, size=size, device="cpu", **kw)
    win, mag = sel[4], sel[5]
    if revise is None:
        ref = psi
        r = 0
    else:
        ref, _ = filter.revise_center(psi, size=revise)
        r = revise // 2
    out = np.empty(win.shape)
    for a in range(win.shape[0]):
        for b in range(win.shape[1]):
            j, i = a + e, b + e
            c_ref = ref[j - r, i - r]
            phi0 = np.angle(u[j - 1:j + 2, i - 1:i + 2].sum())
            anchor = c_ref if variant == "centre" else phi0
            rcentre = c_ref if variant in ("centre", "literal") else phi0
            rho = mag[a, b] if coherence is None else coherence[j, i]
            pxi = NOISE.psi_xi(np.array([rho]))[0]
            sv2 = NOISE.sigma_v2(np.array([rho]))[0]
            pts = np.array([psi[j + dy, i + dx] for dx, dy in windows(win[a, b])])
            d = wrap(pts - anchor)
            delta = wrap(rcentre - anchor)
            keep = (d > delta - pxi) & (d <= delta + pxi)
            if not keep.any():
                v = wrap(rcentre)
                out[a, b] = v + 2 * np.pi if v <= -np.pi else v
                continue
            d = d[keep]
            m = d.mean()
            var = max((d * d).mean() - m * m, 0.0)
            bw = max(0.0, (var - sv2) / var) if var > 0 else 0.0
            mean = np.angle(np.exp(1j * pts[keep]).sum()) if variant == "complex" else anchor + m
            c = psi[j, i] if centre == "observed" else c_ref
            v = wrap(mean + bw * wrap(c - mean))
            out[a, b] = v + 2 * np.pi if v <= -np.pi else v
    return out


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("model,size", [("vieira", 11), ("vieira", 9), ("lee", 11)])
def test_matches_numpy_reference(model, size, variant):
    z = image(34, 37, 1)
    wins = filter.LeeWindows() if model == "lee" else filter.MaskList(size)
    got = filter.lee2020_filter(z, NOISE, size=size, model=model, variant=variant, device="cpu")[0]
    want = reference(z, wins.window, size, model=model, variant=variant)
    # "complex" reads e^{j psi} at the input's f32 precision (shared with the window selection),
    # the reference uses f64 phasors: they differ by ~1e-8 rad. The linear means do not depend on it.
    tol = 1e-7 if variant == "complex" else 1e-12
    assert got.shape == want.shape == (34 - 2 * (size // 2), 37 - 2 * (size // 2))
    np.testing.assert_allclose(wrap(got - want), 0, atol=tol)


def test_options_match_the_reference():
    z = image(30, 30, 2)
    coh = np.random.default_rng(3).random((30, 30))
    w = filter.MaskList(11).window
    for kw in [dict(coherence=coh), dict(revise=None, variant="literal"), dict(revise=5, centre="revised"),
               dict(revise=5, centre="revised", variant="centre")]:
        got = filter.lee2020_filter(z, NOISE, size=11, device="cpu", **kw)[0]
        tol = 1e-7 if kw.get("variant", "complex") == "complex" else 1e-12
        np.testing.assert_allclose(wrap(got - reference(z, w, 11, **kw)), 0, atol=tol)


def test_outputs_and_devices():
    z = image(40, 45, 4)
    phase, b, rho, count = filter.lee2020_filter(z, NOISE, device="cpu")
    assert phase.dtype == np.float64 and count.dtype == np.uint32
    assert np.all((phase > -np.pi) & (phase <= np.pi))
    assert np.all((b >= 0) & (b <= 1)) and np.all(count >= 0) and np.all(count <= 49)
    single = filter.lee2020_filter(z, NOISE, device="single")
    for x, y in zip((phase, b, rho, count), single):
        np.testing.assert_array_equal(x, y)
    same = filter.lee2020_filter(z, NOISE, same=True, model="lee")
    assert all(a.shape == (40, 45) for a in same)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("centre", ["observed", "revised"])
def test_gpu_matches_cpu(variant, centre):
    """`device="gpu"` (native f32 kernel) against the f64 CPU filter: phase within f32 rounding
    except at rare near-ties, the same count almost everywhere. Without a GPU it falls back to
    "cpu" with a RuntimeWarning and is then identical."""
    z = image(50, 61, 8, sigma=1.2)
    coh = np.random.default_rng(9).uniform(0.2, 0.95, z.shape)
    for kw in ({}, {"coherence": coh}, {"model": "lee"}):
        cpu = filter.lee2020_filter(z, NOISE, variant=variant, centre=centre, device="cpu", **kw)
        import warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            gpu = filter.lee2020_filter(z, NOISE, variant=variant, centre=centre, device="gpu", **kw)
        if any(issubclass(x.category, RuntimeWarning) for x in w):
            for a, b in zip(cpu, gpu):
                np.testing.assert_array_equal(a, b)
            continue
        d = np.abs(wrap(gpu[0] - cpu[0]))
        assert np.median(d) < 1e-6 and np.mean(d > 1e-3) <= 5e-3
        assert np.mean(gpu[3] != cpu[3]) <= 5e-3
        np.testing.assert_allclose(gpu[2], cpu[2], atol=1e-5)
        assert gpu[0].shape == cpu[0].shape and gpu[3].dtype == np.uint32


def test_gpu_same_shape():
    z = image(33, 40, 10)
    assert all(a.shape == (33, 40) for a in filter.lee2020_filter(z, NOISE, device="gpu", same=True))


def test_reduces_the_error():
    clean = image(64, 64, 5, sigma=0.0)
    noisy = image(64, 64, 5, sigma=0.6)
    e = 4  # default window: vieira 9x9
    truth = np.angle(clean)[e:-e, e:-e]
    before = np.mean(wrap(np.angle(noisy)[e:-e, e:-e] - truth) ** 2)
    after = np.mean(wrap(filter.lee2020_filter(noisy, NOISE)[0] - truth) ** 2)
    assert after < 0.5 * before


def test_argument_validation():
    z = image(20, 20, 6)
    with pytest.raises(ValueError, match="device"):
        filter.lee2020_filter(z, NOISE, device="burn")
    with pytest.raises(ValueError, match="variant"):
        filter.lee2020_filter(z, NOISE, variant="x")
    with pytest.raises(ValueError, match="centre"):
        filter.lee2020_filter(z, NOISE, centre="x")
    with pytest.raises(ValueError, match="revise"):
        filter.lee2020_filter(z, NOISE, revise=4)
    with pytest.raises(ValueError, match="revise"):
        filter.lee2020_filter(z, NOISE, size=9, revise=11)
    with pytest.raises(ValueError, match="trim"):
        filter.lee2020_filter(z, NOISE, revise=3, trim=5)
    with pytest.raises(ValueError, match="coherence"):
        filter.lee2020_filter(z, NOISE, coherence=np.ones((5, 5)))
    with pytest.raises(ValueError, match="lee"):
        filter.lee2020_filter(z, NOISE, model="lee", size=9)


def test_defaults_are_vieira_9x9_and_revised_centre():
    z = image(30, 32, 8)
    default = filter.lee2020_filter(z, NOISE)
    explicit = filter.lee2020_filter(z, NOISE, model="vieira", size=9, centre="revised", variant="complex", device="gpu")
    for a, b in zip(default, explicit):
        np.testing.assert_array_equal(a, b)
    assert default[0].shape == (30 - 8, 32 - 8)
    assert filter.lee2020_filter(z, NOISE, model="lee")[0].shape == (30 - 10, 32 - 10)
    assert filter.sar_filter(z, device="cpu")[0].shape == (30 - 8, 32 - 8)
