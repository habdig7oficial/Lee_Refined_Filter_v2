#!/usr/bin/env python3
r"""Visual check of Step 3 (revised centre estimate, `filter.revise_center`), K = 3 and 5.

    binds/python/.env/bin/python scripts/revise_check.py

Writes ``docs/revise/revise_{phi_raster_noisy,swiss_alps}.png`` and prints the numbers quoted in
``optimizations.md`` (section 19). Theory for the revised fraction (n = K^2, t = n // 4):

* i.i.d. noise with a spread well below pi (unwrapping changes nothing): the centre's rank is
  uniform, revised with probability 2t/n (4/9 for 3x3, 12/25 for 5x5);
* uniform (fully decorrelated) phase: the window is unwrapped *around the centre*, so the
  n - 1 neighbours fall below it with probability 1/2 each; its rank is 1 + Bin(n - 1, 1/2) and
  it is revised with probability 2 P(B <= t - 1) (7.0 % for 3x3, 0.66 % for 5x5);
* a smooth fringe (locally linear ramp): the centre is the median, never revised.
"""
from math import comb
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

import insar_phase_filter as filter

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "revise"
OUT.mkdir(parents=True, exist_ok=True)
TEXT, TEXT2 = "#191919", "#666666"
REVISED = ListedColormap(["#ffffff", "#1757ac"])  # not revised / revised
SEQ = ListedColormap(["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "axes.titlecolor": TEXT, "figure.dpi": 110,
                     "savefig.bbox": "tight"})


def theory(k):
    n, t = k * k, k * k // 4
    return {"theory_iid": 2 * t / n,
            "theory_uniform": 2 * sum(comb(n - 1, b) for b in range(t)) / 2 ** (n - 1)}


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def check(name, psi, coherence=None):
    res = {}
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.4), layout="constrained")
    axes[0].imshow(psi, cmap="twilight", vmin=-np.pi, vmax=np.pi, interpolation="nearest")
    axes[0].set_title(f"input phase ({name}, {psi.shape[0]}x{psi.shape[1]})")
    for ax, k in zip(axes[1:3], [3, 5]):
        rev, mask = filter.revise_center(np.ascontiguousarray(psi, dtype=np.float64), size=k, parallel=True)
        r = k // 2
        frac = float(mask.mean())
        change = np.abs(wrap(rev - psi[r:-r, r:-r]))[mask]
        res[k] = {"revised": frac, **theory(k),
                  "median_change": float(np.median(change)) if change.size else 0.0}
        if coherence is not None:
            coh = coherence[r:-r, r:-r]
            bins = [0, 0.2, 0.4, 0.6, 0.8, 1.01]
            res[k]["by_coherence"] = {f"{a:.1f}-{min(b, 1):.1f}": float(mask[(coh >= a) & (coh < b)].mean())
                                      for a, b in zip(bins, bins[1:]) if ((coh >= a) & (coh < b)).any()}
        ax.imshow(mask, cmap=REVISED, vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(f"revised centres, {k}x{k} (t = {k * k // 4}): {100 * frac:.1f} %")
        if k == 3:
            delta = np.zeros(mask.shape)
            delta[mask] = change
    im = axes[3].imshow(delta, cmap=SEQ, vmin=0, vmax=np.pi, interpolation="nearest")
    axes[3].set_title("|revised - original|, 3x3 (rad)")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im, ax=axes[3], shrink=0.8)
    fig.savefig(OUT / f"revise_{name}.png")
    plt.close(fig)
    return res


if __name__ == "__main__":
    out = {}
    with h5py.File(ROOT / "inputs" / "phi_raster_noisy.h5") as f:
        out["phi_raster_noisy"] = check("phi_raster_noisy", f["data"][()].astype(np.float64))
    with h5py.File(ROOT / "inputs" / "swiss_alps.h5") as f:
        g = f["science/LSAR/RIFG/swaths/frequencyA/interferogram/HH"]
        sl = np.s_[4000:4512, 5000:5512]  # 512x512 crop (inside the crop of model_comparison.md)
        out["swiss_alps"] = check("swiss_alps", np.angle(g["wrappedInterferogram"][sl]).astype(np.float64),
                                  g["coherenceMagnitude"][sl])
    # controls: pure noise and a smooth ramp
    rng = np.random.default_rng(0)
    noise = rng.uniform(-np.pi, np.pi, (512, 512))
    y, x = np.mgrid[0:512, 0:512]
    ramp = wrap(0.3 * x - 0.2 * y)
    for name, z in [("uniform_noise", noise), ("linear_ramp", ramp)]:
        out[name] = {k: {"revised": float(filter.revise_center(z, size=k, parallel=True)[1].mean()), **theory(k)}
                     for k in [3, 5]}
    # i.i.d. Gaussian phase noise, sigma = 0.5 rad (spread well below pi)
    gauss = 0.5 * rng.standard_normal((512, 512))
    out["gaussian_0.5"] = {k: {"revised": float(filter.revise_center(gauss, size=k, parallel=True)[1].mean()), **theory(k)}
                           for k in [3, 5]}
    import json
    print(json.dumps(out, indent=1))
