"""Phase-noise models against independent references: `python -m pytest binds/python/test/test_noise.py`.

* Lee (1994) pdf vs SciPy's `hyp2f1` (where the direct formula does not cancel).
* Gierull (2021) pdf vs a line-by-line transcription of the authors' R code
  (`tests/gierull/gierull_base.R`), R semantics included.
"""
import numpy as np
import pytest
from scipy.special import gammaln, hyp2f1

import insar_phase_filter as filter

PI = np.pi


def lee_scipy(psi, rho, L):
    """Lee et al. (1994) pdf, direct formula with SciPy's 2F1."""
    b = rho * np.cos(psi)
    t1 = np.exp(gammaln(L + 0.5) - gammaln(L) + L * np.log(1 - rho * rho) - (L + 0.5) * np.log(1 - b * b)) * b / (2 * np.sqrt(PI))
    return t1 + (1 - rho * rho) ** L / (2 * PI) * hyp2f1(L, 1, 0.5, b * b)


def r_seq(a, b):
    """R's `a:b`, which counts down when a > b."""
    return list(range(a, b + 1)) if a <= b else list(range(a, b - 1, -1))


def gierull_r(x, r, theta, L):
    """Transcription of `dFuncGierullEq7` (gierull_base.R), 1-based vectors emulated with dicts."""
    r = abs(r)
    beta = r * np.cos(x - theta)
    soma1 = 0.5 * beta * np.exp(L * np.log(1 - r**2) + gammaln(L + 0.5) - (L + 0.5) * np.log(1 - beta**2) - gammaln(L)) / np.sqrt(PI)
    soma2 = 0.5 * np.exp(L * np.log(1 - r**2) + gammaln(L - 0.5) - L * np.log(1 - beta**2) - gammaln(L)) / PI**1.5
    soma3 = beta * np.arcsin(beta) * np.exp(L * np.log(1 - r**2) + gammaln(L - 0.5) + np.log(L - 0.5)
                                            - (L + 0.5) * np.log(1 - beta**2) - gammaln(L)) / PI**1.5
    y = 0.5 - L
    vet = {i: 0.0 for i in range(1, L)}
    vet[1] = 1.0
    for i in r_seq(2, L - 1):
        vet[i] = y + i - 1
    gammaratioln = {i: np.log(abs(vet[i])) for i in r_seq(1, L - 1)}
    soma4 = 0.0
    for i in r_seq(1, L - 1):
        soma4 += (-1) ** (i + 1) * (-1) ** (i - 1) * np.exp(
            L * np.log(1 - r**2) + gammaln(L - i) - gammaln(L) + sum(gammaratioln[k] for k in range(1, i + 1))
            + np.log(1 + (2 * i - 1) * beta**2) - (i + 1) * np.log(1 - beta**2)) * 0.25 / PI
    return soma1 + soma2 + soma3 + soma4


PSI = np.linspace(-PI, PI, 121)


@pytest.mark.parametrize("L", [1.0, 1.5, 2.0, 3.49, 8.0, 16.0, 40.0])
@pytest.mark.parametrize("rho", [0.2, 0.7, 0.95])
def test_lee_matches_scipy(L, rho):
    got = filter.noise_pdf(PSI, rho, L, model="lee")
    want = lee_scipy(PSI, rho, L)
    # SciPy's direct formula cancels in the tail (beta < 0): compare where it is reliable
    ok = rho * np.cos(PSI) >= 0
    np.testing.assert_allclose(got[ok], want[ok], rtol=1e-11)
    assert (got >= 0).all()


@pytest.mark.parametrize("L", [3, 5, 8, 16, 32])
@pytest.mark.parametrize("rho", [0.3, 0.7, 0.9])
def test_gierull_matches_authors_r_code(L, rho):
    """Same values as the authors' R code. In the tail (beta < 0) both evaluate Gierull's form,
    whose negative first term S1 cancels against the rest: there both carry rounding noise of order
    eps * |S1| (the R code even returns negative densities, e.g. -5.5e-14 at L = 16, rho = 0.7,
    where the true value is ~1e-20), so the tail is compared at that scale."""
    got = filter.noise_pdf(PSI, rho, L, model="gierull")
    want = np.array([gierull_r(x, rho, 0.0, L) for x in PSI])
    b = rho * np.cos(PSI)
    s1 = np.abs(0.5 * b * np.exp(L * np.log(1 - rho**2) + gammaln(L + 0.5) - (L + 0.5) * np.log(1 - b**2) - gammaln(L)) / np.sqrt(PI))
    head = b >= 0
    np.testing.assert_allclose(got[head], want[head], rtol=1e-12)
    assert (np.abs(got - want) <= 1e-12 * (np.abs(want) + s1)).all()


def test_gierull_tail_noise_vs_lee():
    """Where Gierull's form only carries rounding noise, the Lee form (connection formula,
    no cancellation) is accurate: it matches SciPy wherever SciPy is reliable, and is >= 0."""
    rho, L = 0.95, 32
    lee = filter.noise_pdf(PSI, rho, float(L), model="lee")
    gier = filter.noise_pdf(PSI, rho, L, model="gierull")
    tail = rho * np.cos(PSI) < 0
    assert (lee >= 0).all() and lee[tail].max() < 1e-33
    # Gierull's tail values are rounding noise (~1e-14, some negative), far above the true ~1e-34
    assert np.abs(gier[tail] - lee[tail]).max() > 1e10 * lee[tail].max()
    assert gier.min() < 0


def test_authors_r_code_is_wrong_for_two_looks():
    """For L = 2, R's `2:(L-1)` is `2:1`, which counts down and overwrites `vet[1] = 1` with
    `y = -1.5`: the k = 1 term gets a factor 1.5 instead of 1 (an empty gamma-ratio product). Ours
    equals the Lee pdf; the transcription of the R code does not."""
    rho = 0.7
    ours = filter.noise_pdf(PSI, rho, 2, model="gierull")
    np.testing.assert_allclose(ours, filter.noise_pdf(PSI, rho, 2.0, model="lee"), rtol=1e-12)
    r_code = np.array([gierull_r(x, rho, 0.0, 2) for x in PSI])
    assert np.abs(r_code - ours).max() > 1e-2


def test_noise_tables():
    t = filter.NoiseTable("lee", 8.0, xi=0.9)
    tn = filter.NoiseTable("lee", 8.0, xi=0.9, normalized=True)
    assert abs(t.psi_xi(np.array([0.0]))[0] - 0.9 * PI) < 1e-9
    assert abs(t.sigma_v2(np.array([0.0]))[0] - (0.9 * PI) ** 3 / (3 * PI)) < 1e-9
    rho = np.linspace(0, 0.999, 300)
    np.testing.assert_allclose(tn.sigma_v2(rho), t.sigma_v2(rho) / 0.9, rtol=1e-12)
    assert (np.diff(t.psi_xi(rho)) < 0).all() and (np.diff(t.sigma_v2(rho)) < 0).all()
    assert t.interpolation == "chebyshev" and "chebyshev" in repr(t)
    with pytest.warns(DeprecationWarning):
        p = filter.NoiseTable("lee", 8.0, interpolation="pchip", table_size=256)
    assert p.interpolation == "pchip" and p.intervals == 256
    np.testing.assert_allclose(p.psi_xi(rho), t.psi_xi(rho), atol=1e-7)
    # same function for integer L: the tables agree
    g = filter.NoiseTable("gierull", 8, xi=0.9)
    np.testing.assert_allclose(g.psi_xi(rho), t.psi_xi(rho), rtol=1e-8)
    assert t.psi_xi(np.zeros((2, 3))).shape == (2, 3)
    with pytest.raises(ValueError):
        filter.NoiseTable("gierull", 1.0)
    with pytest.raises(ValueError):
        filter.noise_pdf(PSI, 0.5, 4.0, model="normal")


def test_kl_matches_high_precision():
    """mpmath reference values (40 digits) of the paper's Table 2 measure."""
    for L, want in [(3, 5.35019e-3), (20, 1.50089e-4), (100, 6.00302e-6)]:
        assert abs(filter.noise_kl("lee", L + 0.49, "gierull", L, 0.7) - want) <= 1e-4 * want


def test_noise_stats_defaults_and_modes():
    import warnings
    rho = np.linspace(0, 0.999, 50)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the recommended configuration must not warn
        s = filter.NoiseStats(8.0)
        d = filter.NoiseStats(8.0, lookup=False)
    assert (s.distribution, s.lookup, s.xi, s.normalized, s.interpolation) == ("lee", True, 0.9, False, "chebyshev")
    np.testing.assert_allclose(s.psi_xi(rho), d.psi_xi(rho), rtol=2e-14)
    np.testing.assert_allclose(s.sigma_v2(rho), d.sigma_v2(rho), rtol=2e-14)


@pytest.mark.parametrize("lookup", [True, False])
def test_noise_stats_gierull_warns(lookup):
    with pytest.warns(UserWarning, match="not recommended"):
        g = filter.NoiseStats(16, distribution="gierull", lookup=lookup)
    rho = np.array([0.3, 0.7, 0.95])
    np.testing.assert_allclose(g.psi_xi(rho), filter.NoiseStats(16.0).psi_xi(rho), atol=1e-6)
    with pytest.warns(UserWarning) as rec:
        g = filter.NoiseStats(3.49, distribution="gierull", lookup=lookup)
    msgs = [str(w.message) for w in rec]
    assert len(msgs) == 2 and "not recommended" in msgs[0] and "rounded to 3" in msgs[1]
    assert g.effective_looks == 3.0
    with pytest.raises(ValueError):
        filter.NoiseStats(8.0, distribution="normal")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
