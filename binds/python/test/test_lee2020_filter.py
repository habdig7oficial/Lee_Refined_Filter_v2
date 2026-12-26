"""`filter.lee2020_filter`: the full refined filter (revision, window selection, sigma range, MMSE).

The reference below re-implements eqs. 3-7 in NumPy from the public pieces (`sar_filter` for the
chosen window, `revise_center`, `NoiseStats`, the window point lists), so it checks the Rust stage
against the formulas, not against itself.
"""
import numpy as np
import pytest

import insar_phase_filter as filter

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
    # f64 phases of the complex64 input, as the library computes them
    psi = np.angle(z.astype(np.complex128))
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
    # the reference implements fixed w = 3 strips; the adaptive width is tested separately
    fixed = {} if model == "lee" else {"width": 3.0}
    got = filter.lee2020_filter(z, NOISE, size=size, model=model, variant=variant, device="cpu", **fixed)[0]
    want = reference(z, wins.window, size, model=model, variant=variant)
    # psi and e^{j psi} in f64 on both sides (the library widens complex64 before arg)
    tol = 1e-12
    assert got.shape == want.shape == (34 - 2 * (size // 2), 37 - 2 * (size // 2))
    np.testing.assert_allclose(wrap(got - want), 0, atol=tol)


def test_options_match_the_reference():
    z = image(30, 30, 2)
    coh = np.random.default_rng(3).random((30, 30))
    w = filter.MaskList(11).window
    for kw in [dict(coherence=coh), dict(revise=None, variant="literal"), dict(revise=5, centre="revised"),
               dict(revise=5, centre="revised", variant="centre")]:
        got = filter.lee2020_filter(z, NOISE, size=11, device="cpu", width=3.0, **kw)[0]
        tol = 1e-12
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


def test_strip_width_option():
    """`width=None` (default) is the adaptive MMSE strip width; a number fixes it (sizes 9 and 11,
    any width of `MaskList.supported_widths`); the selection always uses the w = 3 strips."""
    assert filter.MaskList(9).width == 3.0
    widths = filter.MaskList.supported_widths(9)
    assert widths == [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0]
    assert filter.MaskList.supported_widths(7) == [3.0]
    narrow, wide = filter.MaskList(9, 2.0), filter.MaskList(9, 4.0)
    assert narrow.width == 2.0 and all(narrow.len(q) < wide.len(q) for q in range(narrow.num_windows()))
    z = image(48, 52, 12, sigma=1.0)
    phase, b, rho, count, width = filter.lee2020_filter(z, NOISE, device="cpu", with_width=True)
    assert width.shape == phase.shape and set(np.unique(width)) <= set(widths) | {0.0}
    # every adaptive pixel is the fixed-width filter of the width it reports (Omega: width 0)
    for w in np.unique(width):
        fixed = filter.lee2020_filter(z, NOISE, device="cpu", width=3.0 if w == 0 else float(w))
        m = width == w
        for x, y in zip((phase, b, rho, count), fixed):
            np.testing.assert_array_equal(x[m], y[m])
    fixed3 = filter.lee2020_filter(z, NOISE, device="cpu", width=3.0, with_width=True)
    assert set(np.unique(fixed3[4])) <= {0.0, 3.0}
    # sizes without extra widths: w = 3 only
    assert filter.lee2020_filter(z, NOISE, size=7, device="cpu")[0].shape == (42, 46)
    with pytest.raises(ValueError, match="width"):
        filter.lee2020_filter(z, NOISE, size=7, width=2.0)
    with pytest.raises(ValueError, match="width"):
        filter.lee2020_filter(z, NOISE, width=2.2)
    with pytest.raises(ValueError, match="width"):
        filter.lee2020_filter(z, NOISE, model="lee", width=2.0)


def test_adaptive_width_on_gpu():
    z = image(60, 64, 13, sigma=1.0)
    cpu = filter.lee2020_filter(z, NOISE, device="cpu", with_width=True)
    gpu = filter.lee2020_filter(z, NOISE, device="gpu", with_width=True)
    assert np.mean(cpu[4] != gpu[4]) <= 5e-3
    d = np.abs(wrap(cpu[0] - gpu[0]))
    assert np.median(d) < 1e-6 and np.mean(d > 1e-3) <= 5e-3


def test_fringe_rate():
    """k-hat is the gradient magnitude on a plane, 0 on a constant phase; shape (R - 2e, C - 2e)."""
    y, x = np.mgrid[0:30, 0:40]
    z = np.exp(1j * (0.3 * x - 0.4 * y)).astype(np.complex64)
    k = filter.fringe_rate(z, 9)
    assert k.shape == (22, 32)
    np.testing.assert_allclose(k, 0.5, atol=1e-6)
    assert np.all(filter.fringe_rate(np.ones((20, 20), np.complex64), 11) == 0)
    with pytest.raises(ValueError, match="odd"):
        filter.fringe_rate(z, 8)


def _gpu_available():
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        filter.lee2020_filter(image(20, 20, 1), NOISE, device="gpu")
    return not any(issubclass(x.category, RuntimeWarning) for x in w)


@pytest.mark.parametrize("precision, median, outliers", [("df64", 1e-11, 0.0), (None, 1e-11, 0.0), ("df64-sums", 2e-7, 5e-3), ("f32", 1e-6, 5e-3)])
def test_gpu_precision_matches_cpu(precision, median, outliers):
    """`precision`: double-f32 ("df64", the default) agrees with the f64 CPU to ~1e-13 rad with no
    outlier; "df64-sums" and "f32" to f32 rounding except at rare near-ties."""
    if not _gpu_available():
        pytest.skip("no GPU")
    z = image(64, 80, 12, sigma=1.2)
    for kw in ({}, {"coherence": np.random.default_rng(13).uniform(0.2, 0.95, z.shape)}, {"model": "lee"}):
        cpu = filter.lee2020_filter(z, NOISE, device="cpu", **kw)
        gpu = filter.lee2020_filter(z, NOISE, device="gpu", precision=precision, **kw)
        d = np.abs(wrap(gpu[0] - cpu[0]))
        assert gpu[0].dtype == np.float64
        assert np.median(d) < median and np.mean(d > 1e-3) <= outliers, (precision, np.median(d), np.mean(d > 1e-3))
        if precision in ("df64", None):
            np.testing.assert_array_equal(gpu[3], cpu[3])
            assert d.max() < 1e-11


def test_precision_validation():
    z = image(20, 20, 6)
    with pytest.raises(ValueError, match="precision"):
        filter.lee2020_filter(z, NOISE, precision="f16")
    with pytest.raises(ValueError, match="precision"):
        filter.sar_filter(z, precision="double")
    # ignored on the CPU
    a = filter.lee2020_filter(z, NOISE, device="cpu", precision="f32")
    b = filter.lee2020_filter(z, NOISE, device="cpu")
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


def test_sar_filter_precision():
    """The selection alone in each precision: df64 matches the f64 CPU's magnitudes to ~1e-13."""
    if not _gpu_available():
        pytest.skip("no GPU")
    z = image(50, 60, 14, sigma=0.8)
    cpu = filter.sar_filter(z, device="cpu")
    for p, tol in (("df64", 1e-12), ("df64-sums", 1e-5), ("f32", 1e-5)):
        gpu = filter.sar_filter(z, device="gpu", precision=p)
        same = (gpu[4] == cpu[4]) & (gpu[3] == cpu[3])
        assert same.mean() > 0.99
        assert np.abs(gpu[5] - cpu[5])[same].max() < tol, p
        assert np.abs(gpu[2] - cpu[2]).max() < tol, p


def test_table_size():
    """`table_size` sets the grid of the deprecated PCHIP table: explicit, or None (1024 on the
    CPU / df64 GPU, 256 on the f32 GPU); a finer table changes psi_xi by at most its interpolation
    error. With the Chebyshev default it is ignored, with a warning."""
    rho = np.linspace(0.0, 0.99, 500)
    with pytest.warns(DeprecationWarning, match="deprecated"):
        fine = filter.NoiseStats(4.0, table_size=4096, interpolation="pchip")
        default = filter.NoiseStats(4.0, interpolation="pchip")
        coarse = filter.NoiseStats(4.0, table_size=256, interpolation="pchip")
    assert default.table_size is None and fine.table_size == 4096 and fine.interpolation == "pchip"
    assert np.abs(default.psi_xi(rho) - fine.psi_xi(rho)).max() < 3e-10
    assert np.abs(coarse.psi_xi(rho) - fine.psi_xi(rho)).max() < 1e-7
    assert "table_size=4096" in repr(fine)
    with pytest.raises(ValueError, match="table_size"):
        filter.NoiseStats(4.0, table_size=1)
    with pytest.warns(UserWarning, match="ignored"):
        filter.NoiseStats(4.0, table_size=512)
    with pytest.raises(ValueError, match="interpolation"):
        filter.NoiseStats(4.0, interpolation="linear")
    # the f32 GPU uses the 256 PCHIP table by default: same result as an explicit 256 table
    if _gpu_available():
        z = image(40, 48, 15)
        a = filter.lee2020_filter(z, default, device="gpu", precision="f32")
        b = filter.lee2020_filter(z, coarse, device="gpu", precision="f32")
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)


def test_chebyshev_matches_direct():
    """The default (Chebyshev) table equals the direct solve to its rounding level, for embedded
    (L = 4) and built (L = 4.5) tables."""
    import warnings
    rho = np.linspace(0.0, 0.999, 300)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for looks in (4.0, 4.5):
            t, d = filter.NoiseStats(looks), filter.NoiseStats(looks, lookup=False)
            assert t.interpolation == "chebyshev"
            np.testing.assert_allclose(t.psi_xi(rho), d.psi_xi(rho), rtol=2e-14, atol=0)
            np.testing.assert_allclose(t.sigma_v2(rho), d.sigma_v2(rho), rtol=2e-14, atol=0)
