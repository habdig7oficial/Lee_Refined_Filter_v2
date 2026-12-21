#!/usr/bin/env python3
r"""End-to-end validation of ``filter.lee2020_filter`` (Lee et al., 2020), CPU.

Run from the repository root after ``maturin develop --release`` (binds/python):

    binds/python/.env/bin/python scripts/lee2020_validate.py

Writes figures to ``docs/filter_validation/`` and every number used in ``filter_validation.md``
to ``docs/filter_validation/numbers.json``.

Simulation (known truth)
------------------------
Two smooth phase surfaces :math:`\varphi` (a ramp plus Gaussian hills): "gentle" (fringe rate up
to about 0.45 rad/px; at L = 1, |rho| = 0.3 it has as many residues as the paper's Table I) and
"steep" (the same surface x 3.3, up to about 1.7 rad/px), and :math:`L`-look interferograms with coherence :math:`|\rho|`: per look,
:math:`s_1 = a`, :math:`s_2 = (|\rho| a + \sqrt{1 - |\rho|^2}\, n)\, e^{-j\varphi}` with
:math:`a, n \sim \mathcal{CN}(0, 1)`, and :math:`z = \frac1L \sum s_1 s_2^*`. The phase of :math:`z`
then follows the Lee (1994) pdf with these :math:`|\rho|` and :math:`L` around :math:`\varphi`.

Metrics, as Table I of the paper: residues (non-zero 2x2 loop sums of wrapped differences),
mean and variance of :math:`\operatorname{wrap}(\hat\psi - \varphi)`, plus the RMS and the run time.
All on the common interior (margin 5) so every configuration is scored on the same pixels.

Real data: ``swiss_alps`` (NISAR L-band, 6 x 5 looks) crop with its coherence raster: residues
and pseudo-coherence (eq. 12, 3x3 window), no truth.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

import insar_phase_filter as filter

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "filter_validation"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "figure.dpi": 110, "savefig.bbox": "tight",
})

E = 5  # common margin (11x11 windows)
SIZE = 512
RHOS = [0.3, 0.5, 0.7, 0.9]
LOOKS = [1, 4]

VARIANTS = ["centre", "literal", "anchor", "complex"]
OBS = dict(centre="observed")  # the comparisons below were made with eq. 6 on the observed centre
# (label, lee2020_filter keyword arguments, use the true coherence raster)
FILTERS = (
    # MMSE variants (A = literal, B = anchor, C = complex) on vieira 11x11 and on the paper's windows
    [(f"vieira 11x11, {v}", dict(model="vieira", size=11, variant=v, **OBS), True) for v in VARIANTS]
    + [(f"lee, {v}", dict(model="lee", variant=v, **OBS), True) for v in VARIANTS]
    # window sets, default variant
    + [("vieira 9x9, complex", dict(model="vieira", size=9, **OBS), True),
       ("lee doubled IDW, complex", dict(model="lee", idw="doubled", **OBS), True)]
    # ablations
    + [("vieira 11x11, literal, no revision", dict(model="vieira", size=11, variant="literal", revise=None, **OBS), True),
       ("vieira 11x11, complex, revised centre in eq. 6", dict(model="vieira", size=11, centre="revised"), True),
       ("default: vieira 9x9, complex, revised centre", dict(), True),
       ("vieira 11x11, complex, local coherence", dict(model="vieira", size=11, **OBS), False)]
)
VCOL = {"centre": "#6a4ce2", "literal": YELLOW, "anchor": AQUA, "complex": BLUE}
WINDOW_SETS = ["vieira 11x11, complex", "vieira 9x9, complex", "lee, complex", "lee doubled IDW, complex"]
WCOL = {"vieira 11x11, complex": (BLUE, "-"), "vieira 9x9, complex": (AQUA, "-"),
        "lee, complex": (ORANGE, "-"), "lee doubled IDW, complex": (ORANGE, "--")}
TRUTHS = {"gentle": 0.3, "steep": 1.0}
numbers: dict = {}


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def truth(n=SIZE, seed=0, scale=1.0):
    """Ramp + Gaussian hills, times ``scale``: smooth, every direction."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n].astype(float)
    phi = 0.15 * x + 0.05 * y
    for _ in range(14):
        cx, cy = rng.uniform(0, n, 2)
        s = rng.uniform(25, 70)
        h = rng.uniform(-60, 60)
        phi += h * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s * s))
    return scale * phi


def simulate(phi, rho, looks, seed):
    rng = np.random.default_rng(seed)
    shape = (looks,) + phi.shape
    cn = lambda: (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)
    a, n = cn(), cn()
    s2 = (rho * a + np.sqrt(1 - rho * rho) * n) * np.exp(-1j * phi)
    return (a * np.conj(s2)).mean(axis=0).astype(np.complex64)


def residues(psi):
    """Number of non-zero 2x2 loop integrals of the wrapped phase."""
    d1 = wrap(psi[:-1, 1:] - psi[:-1, :-1])
    d2 = wrap(psi[1:, 1:] - psi[:-1, 1:])
    d3 = wrap(psi[1:, :-1] - psi[1:, 1:])
    d4 = wrap(psi[:-1, :-1] - psi[1:, :-1])
    return int((np.abs(d1 + d2 + d3 + d4) > np.pi).sum())


def boxcar(z, k=5):
    u = z / np.maximum(np.abs(z), 1e-30)
    c = np.cumsum(np.cumsum(np.pad(u, ((1, 0), (1, 0))), 0), 1)
    s = c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]
    return np.angle(s)  # margin k//2


def crop(a, margin):
    c = E - margin
    return a[c:a.shape[0] - c, c:a.shape[1] - c] if c else a


def score(est, phi, seconds):
    d = wrap(est - phi)
    return {"residues": residues(est), "mean": float(d.mean()), "var": float(d.var()),
            "rms": float(np.sqrt((d * d).mean())), "seconds": seconds}


def run_filter(z, noise, kw, coherence):
    t = time.perf_counter()
    out = filter.lee2020_filter(z, noise, coherence=coherence, device="cpu", **kw)
    secs = time.perf_counter() - t
    margin = kw.get("size", 11 if kw.get("model") == "lee" else 9) // 2
    return crop(out[0], margin), crop(out[1], margin), secs


def boxcars(z):
    out = {}
    for k in (5, 9):
        t = time.perf_counter()
        bc = boxcar(z, k)
        out[f"boxcar {k}x{k}"] = (crop(bc, k // 2), time.perf_counter() - t)
    return out


def simulation_study():
    res = {}
    examples = {}
    for tname, scale in TRUTHS.items():
        phi = truth(scale=scale)
        phic = phi[E:-E, E:-E]
        res[tname] = {"max_fringe_rate": float(np.hypot(*np.gradient(phi)).max()), "truth_residues": residues(phic)}
        for looks in LOOKS:
            noise = filter.NoiseStats(float(looks))
            for rho in RHOS:
                z = simulate(phi, rho, looks, seed=int(100 * rho) + looks)
                coh = np.full(z.shape, rho)
                r = {"unfiltered": score(np.angle(z)[E:-E, E:-E], phic, 0.0)}
                for label, (est, secs) in boxcars(z).items():
                    r[label] = score(est, phic, secs)
                    if tname == "gentle" and looks == 1 and rho == 0.3:
                        examples[label] = est
                bmean = {}
                for label, kw, use_raster in FILTERS:
                    est, b, secs = run_filter(z, noise, kw, coh if use_raster else None)
                    r[label] = score(est, phic, secs)
                    bmean[label] = float(b.mean())
                    if tname == "gentle" and looks == 1 and rho == 0.3:
                        examples[label] = est
                r["mean_b"] = bmean
                res[tname][f"L={looks}, rho={rho}"] = r
                if tname == "gentle" and looks == 1 and rho == 0.3:
                    examples["noisy"] = np.angle(z)[E:-E, E:-E]
                    examples["truth"] = phic
    numbers["simulation"] = {"size": SIZE, "rhos": RHOS, "looks": LOOKS, "results": res}

    def metric_figure(name, series, title):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8.2))
        for row, looks in enumerate(LOOKS):
            for label, col, ls in series:
                rs = [res["gentle"][f"L={looks}, rho={r}"][label] for r in RHOS]
                axes[row, 0].plot(RHOS, [max(x["residues"], 0.5) for x in rs], color=col, ls=ls, marker="o", ms=6, label=label)
                axes[row, 1].plot(RHOS, [np.degrees(np.sqrt(x["var"])) for x in rs], color=col, ls=ls, marker="o", ms=6, label=label)
            axes[row, 0].set_yscale("log")
            axes[row, 0].set_ylabel("residues (log; 0 drawn at 0.5)")
            axes[row, 1].set_ylabel("std of phase error (deg)")
            axes[row, 1].set_ylim(bottom=0)
            axes[row, 0].set_title(f"Residues, L = {looks}", color=TEXT, fontsize=10)
            axes[row, 1].set_title(f"Std of wrap(filtered - true), L = {looks}", color=TEXT, fontsize=10)
        for ax in axes[1]:
            ax.set_xlabel("coherence |rho|")
        axes[0, 1].legend(frameon=False, fontsize=8.5)
        fig.suptitle(title, color=TEXT)
        fig.tight_layout()
        fig.savefig(OUT / name)
        plt.close(fig)

    base = [("unfiltered", TEXT2, "-"), ("boxcar 5x5", TEXT2, ":"), ("boxcar 9x9", TEXT2, "-.")]
    metric_figure("variants.png", base + [(f"vieira 11x11, {v}", VCOL[v], "-") for v in VARIANTS],
                  f"MMSE variants, vieira 11x11, gentle fringes, {SIZE - 2 * E}^2 pixels")
    metric_figure("window_sets.png", base + [(l, *WCOL[l]) for l in WINDOW_SETS],
                  "Window sets, complex variant, gentle fringes")

    panels = [("true phase", "truth"), ("noisy, |rho| = 0.3, L = 1", "noisy"), ("boxcar 9x9", "boxcar 9x9"),
              ("centre (first implementation)", "vieira 11x11, centre"), ("A: literal", "vieira 11x11, literal"),
              ("C: complex (default)", "vieira 11x11, complex")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 9), layout="constrained")
    for ax, (t, k) in zip(axes.flat, panels):
        im = ax.imshow(wrap(examples[k]), cmap="twilight", vmin=-np.pi, vmax=np.pi)
        ax.set_title(t + ("" if k in ("truth", "noisy") else f"  ({residues(examples[k])} residues)"), color=TEXT, fontsize=10)
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im, ax=axes, shrink=0.6, label="phase (rad)")
    fig.savefig(OUT / "simulation_maps.png")
    plt.close(fig)


def pseudo_coherence(psi, k=3):
    u = np.exp(1j * psi)
    c = np.cumsum(np.cumsum(np.pad(u, ((1, 0), (1, 0))), 0), 1)
    s = c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]
    return float((np.abs(s) / (k * k)).mean())


def real_study():
    with h5py.File(ROOT / "inputs" / "swiss_alps.h5") as f:
        g = f["science/LSAR/RIFG/swaths/frequencyA/interferogram/HH"]
        r0, c0, n = 4000, 5000, 1024
        z = g["wrappedInterferogram"][r0:r0 + n, c0:c0 + n].astype(np.complex64)
        coh = g["coherenceMagnitude"][r0:r0 + n, c0:c0 + n].astype(np.float64)
    looks = 30.0
    noise = filter.NoiseStats(looks)
    res = {"unfiltered": {"residues": residues(np.angle(z)[E:-E, E:-E]),
                          "pseudo_coherence": pseudo_coherence(np.angle(z)[E:-E, E:-E])}}
    bc = crop(boxcar(z), 2)
    res["boxcar 5x5"] = {"residues": residues(bc), "pseudo_coherence": pseudo_coherence(bc)}
    bc9 = crop(boxcar(z, 9), 4)
    res["boxcar 9x9"] = {"residues": residues(bc9), "pseudo_coherence": pseudo_coherence(bc9)}
    maps = {}
    for label, kw, use_raster in FILTERS:
        est, b, secs = run_filter(z, noise, kw, coh if use_raster else None)
        res[label] = {"residues": residues(est), "pseudo_coherence": pseudo_coherence(est),
                      "mean_b": float(b.mean()), "seconds": secs}
        maps[label] = est
    numbers["real"] = {"crop": [r0, c0, n], "looks": looks, "mean_coherence": float(coh.mean()),
                       "coherence_quartiles": [float(q) for q in np.quantile(coh, [0.25, 0.5, 0.75])],
                       "results": res}

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.8), layout="constrained")
    s = slice(300, 556)  # 256^2 zoom
    axes[0].imshow(coh[E:-E, E:-E][s, s], cmap=ListedColormap(SEQ), vmin=0, vmax=1)
    axes[0].set_title("coherence (zoom 256^2)", color=TEXT, fontsize=10)
    for ax, (t, a) in zip(axes[1:], [("input phase", np.angle(z)[E:-E, E:-E]),
                                     ("vieira 11x11, centre (first implementation)", maps["vieira 11x11, centre"]),
                                     ("vieira 11x11, complex (default)", maps["vieira 11x11, complex"])]):
        im = ax.imshow(a[s, s], cmap="twilight", vmin=-np.pi, vmax=np.pi)
        ax.set_title(t, color=TEXT, fontsize=10)
    for ax in axes:
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im, ax=axes[1:], shrink=0.8, label="phase (rad)")
    fig.savefig(OUT / "swiss_alps.png")
    plt.close(fig)


if __name__ == "__main__":
    simulation_study()
    real_study()
    (OUT / "numbers.json").write_text(json.dumps(numbers, indent=1))
    print(json.dumps(numbers, indent=1))
