"""Revised centre estimate (Step 3): `python -m pytest binds/python/test/test_revise.py`."""
import numpy as np
import pytest

import insar_phase_filter as filter

SORTERS = ["std", "std_unstable", "insertion", "network", "select"]


def wrap(x):
    return x - 2 * np.pi * np.round(x / (2 * np.pi))


def noisy(rows, cols, seed=0, rate=0.05, noise=1.2):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:rows, 0:cols]
    return wrap(rate * x - 0.03 * y + noise * rng.uniform(-1, 1, (rows, cols)))


def paper_rule(psi):
    """The papers' 3x3 rule in plain NumPy: unwrap around the centre, sort the nine, replace the
    centre by the mean of ranks 3..7 if it falls outside them."""
    out = np.empty((psi.shape[0] - 2, psi.shape[1] - 2))
    for j in range(1, psi.shape[0] - 1):
        for i in range(1, psi.shape[1] - 1):
            c = psi[j, i]
            v = np.sort(c + wrap(psi[j - 1:j + 2, i - 1:i + 2].ravel() - c))
            if c < v[2] or c > v[6]:
                m = wrap(np.sum(v[2:7]) / 5)
                c = m + 2 * np.pi if m <= -np.pi else m
            out[j - 1, i - 1] = c
    return out


def test_3x3_matches_the_paper_rule():
    psi = noisy(30, 27, seed=1)
    got, mask = filter.revise_center(psi)
    np.testing.assert_allclose(got, paper_rule(psi), rtol=0, atol=1e-15)
    assert mask.any()


@pytest.mark.parametrize("size", [3, 5, 7, 9, 11])
def test_sorters_and_threads_agree(size):
    psi = noisy(40, 37, seed=size)
    base, mask = filter.revise_center(psi, size=size, sorter="std")
    r = size // 2
    assert base.shape == mask.shape == (40 - 2 * r, 37 - 2 * r)
    for s in SORTERS:
        for par in (False, True):
            got, m = filter.revise_center(psi, size=size, sorter=s, parallel=par)
            np.testing.assert_array_equal(m, mask)
            if s == "select":  # sums in partition order: equal up to rounding
                np.testing.assert_allclose(got, base, rtol=0, atol=1e-14)
            else:
                np.testing.assert_array_equal(got, base)


def test_trim_and_errors():
    psi = noisy(20, 20, seed=3)
    _, default = filter.revise_center(psi, size=5)
    _, none = filter.revise_center(psi, size=5, trim=0)
    assert none.sum() < default.sum()
    with pytest.raises(ValueError):
        filter.revise_center(psi, size=4)
    with pytest.raises(ValueError):
        filter.revise_center(psi, sorter="bogo")
    with pytest.raises(ValueError):
        filter.revise_center(psi, size=3, trim=5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
