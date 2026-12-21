#!/usr/bin/env python3
r"""model::vieira vs model::lee (Lee et al., 2020 windows), up to the window selection.

Run from the repository root after `maturin develop --release` (binds/python):

    binds/python/.env/bin/python scripts/compare_models.py

Writes figures to ``docs/model_comparison/`` and prints every number used in
``model_comparison.md`` (also saved as ``docs/model_comparison/numbers.json``).

Configurations: each model with its default IDW (vieira: doubled angle, lee: literal eq. 9) and
with the other one. All runs use ``device="cpu"`` (f64, bit-identical to ``"single"``).

Directions are compared on screen (counter-clockwise, y up, modulo pi) via ``screen_angle``:
lee window q points like vieira window (20 - q) mod 20.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import filter

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "model_comparison"
OUT.mkdir(parents=True, exist_ok=True)

# Palette (reference instance of the dataviz skill): hue = model, line style = IDW mode.
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "figure.dpi": 110, "savefig.bbox": "tight",
})

VIEIRA, LEE = filter.MaskList(11), filter.LeeWindows()
M = 20
SCREEN = {"vieira": np.array([VIEIRA.screen_angle(q) for q in range(M)]),
          "lee": np.array([LEE.screen_angle(q) for q in range(M)])}
CONFIGS = [  # (label, model, idw, colour, linestyle)
    ("vieira, doubled (default)", "vieira", "doubled", BLUE, "-"),
    ("vieira, literal", "vieira", "literal", BLUE, "--"),
    ("lee, literal (default)", "lee", "literal", ORANGE, "-"),
    ("lee, doubled", "lee", "doubled", ORANGE, "--"),
]
E = 5  # half extent of the 11x11 neighbourhood
numbers: dict = {}


def run(z, model, idw):
    return filter.sar_filter(np.ascontiguousarray(z, dtype=np.complex64), model=model, idw=idw, device="cpu")


def axial_err(a, b):
    """|a - b| for directions modulo pi, in [0, pi/2]."""
    d = np.mod(a - b, np.pi)
    return np.minimum(d, np.pi - d)


def stats(err):
    return {"mean_deg": float(np.degrees(err.mean())), "median_deg": float(np.degrees(np.median(err))),
            "within_half_step": float((err <= np.pi / 40 + 1e-9).mean()),
            "within_one_step": float((err <= np.pi / 20 + 1e-9).mean())}


# ---------------------------------------------------------------------------
# 1. Windows: overlap of lee q with vieira (20 - q) mod 20
# ---------------------------------------------------------------------------
def windows_figure():
    def grid(pts, n=11):
        g = np.zeros((n, n), bool)
        for dx, dy in pts:
            g[dy + n // 2, dx + n // 2] = True
        return g

    jac, rows = [], []
    fig, axes = plt.subplots(4, 5, figsize=(10, 8.6))
    for q, ax in enumerate(axes.flat):
        qv = (M - q) % M
        a, b = grid(LEE.window(q)), grid(VIEIRA.window(qv))
        j = (a & b).sum() / (a | b).sum()
        jac.append(j)
        rows.append({"q_lee": q, "q_vieira": qv, "n_lee": int(a.sum()), "n_vieira": int(b.sum()), "jaccard": float(j)})
        img = np.full((11, 11, 3), 1.0)
        img[a & b] = matplotlib.colors.to_rgb("#4d4d4d")
        img[a & ~b] = matplotlib.colors.to_rgb(ORANGE)
        img[~a & b] = matplotlib.colors.to_rgb(BLUE)
        ax.imshow(img, interpolation="nearest")
        ax.set_xticks(np.arange(-0.5, 11), minor=True)
        ax.set_yticks(np.arange(-0.5, 11), minor=True)
        ax.grid(which="minor", color="#d0d0d0", linewidth=0.5)
        ax.grid(which="major", visible=False)
        ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
        ax.set_title(f"lee {q} / vieira {qv}   J = {j:.2f}", fontsize=8.5, color=TEXT)
    fig.legend(handles=[Patch(color="#4d4d4d", label="both"), Patch(color=ORANGE, label="lee only"),
                        Patch(color=BLUE, label="vieira only")], loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Directional windows on screen: lee q (paper, Fig. 2) vs vieira (20 - q) mod 20", color=TEXT)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(OUT / "windows_overlap.png")
    plt.close(fig)
    pre = [len(LEE.pre_window(s)) for s in range(4)]
    vpre = [len(VIEIRA.pre_window(s)) for s in range(4)] if hasattr(VIEIRA, "pre_window") else None
    numbers["windows"] = {"per_window": rows, "mean_jaccard": float(np.mean(jac)), "min_jaccard": float(np.min(jac)),
                          "lee_pre_points": pre, "vieira_pre_points": vpre, "lee_union": LEE.union_len}


# ---------------------------------------------------------------------------
# 2. Plane fringes, known direction
# ---------------------------------------------------------------------------
def plane(phi, k, sigma, size=64, seed=0):
    """Fringes along screen angle phi (constant phase along it), phase noise sigma."""
    y, x = np.mgrid[0:size, 0:size]
    rng = np.random.default_rng(seed)
    psi = k * (x * np.sin(phi) + y * np.cos(phi)) + sigma * rng.standard_normal(x.shape)
    return np.exp(1j * psi)


def plane_study():
    phis = (np.arange(72) + 0.37) * np.pi / 72  # not aligned with any window
    sigmas = [0.0, 0.4, 0.8, 1.2]
    k = 0.6
    res = {c[0]: {s: [] for s in sigmas} for c in CONFIGS}
    pooled = {c[0]: {s: [] for s in sigmas} for c in CONFIGS}
    omni = {c[0]: {s: [] for s in sigmas} for c in CONFIGS}
    hsel = {c[0]: {s: [] for s in sigmas} for c in CONFIGS}
    agree = {s: [] for s in sigmas}
    for s in sigmas:
        for i, phi in enumerate(phis):
            z = plane(phi, k, s, seed=i)
            qs = {}
            for label, model, idw, *_ in CONFIGS:
                sec, q0, h0, qs_, w, h = run(z, model, idw)
                err = axial_err(SCREEN[model][qs_], phi)
                res[label][s].append(err.mean())
                pooled[label][s].append(err.ravel())
                omni[label][s].append((w == M).mean())
                hsel[label][s].append(h.mean())
                qs[label] = SCREEN[model][qs_]
            agree[s].append((axial_err(qs[CONFIGS[0][0]], qs[CONFIGS[2][0]]) < 1e-9).mean())

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    s_show = 0.8
    for label, _, _, col, ls in CONFIGS:
        ax.plot(np.degrees(phis), np.degrees(res[label][s_show]), color=col, ls=ls, label=label)
    ax.set_xlabel("true fringe direction on screen (deg)")
    ax.set_ylabel("mean angular error of q* (deg)")
    ax.set_title(f"Plane fringes, k = {k} rad/px, phase noise sigma = {s_show} rad", color=TEXT, fontsize=10)
    ax.set_xlim(0, 180)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=8.5)
    ax = axes[1]
    for label, _, _, col, ls in CONFIGS:
        ax.plot(sigmas, [np.degrees(np.mean(res[label][s])) for s in sigmas], color=col, ls=ls, marker="o", ms=6, label=label)
    ax.set_xlabel("phase noise sigma (rad)")
    ax.set_ylabel("mean angular error of q* (deg)")
    ax.set_title("Averaged over 72 directions", color=TEXT, fontsize=10)
    ax.set_ylim(bottom=0)
    ax.axhline(4.5, color=TEXT2, lw=1, ls=":")
    ax.text(sigmas[0], 4.8, "half a window step (4.5 deg)", color=TEXT2, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "plane_error.png")
    plt.close(fig)

    numbers["plane"] = {
        "k": k, "sigmas": sigmas, "directions": len(phis), "image": 64,
        "configs": {label: {str(s): {**stats(np.concatenate(pooled[label][s])),
                                      "worst_direction_mean_deg": float(np.degrees(np.max(res[label][s]))),
                                      "omni_rate": float(np.mean(omni[label][s])),
                                      "mean_h": float(np.mean(hsel[label][s]))} for s in sigmas}
                    for label, *_ in CONFIGS},
        "same_direction_defaults": {str(s): float(np.mean(agree[s])) for s in sigmas},
    }


# ---------------------------------------------------------------------------
# 3. Circular fringes (every direction, increasing fringe rate)
# ---------------------------------------------------------------------------
def circular_study():
    n, kk = 256, 0.0025
    y, x = np.mgrid[0:n, 0:n]
    c = (n - 1) / 2
    dx, dy = x - c, y - c
    psi0 = kk * (dx ** 2 + dy ** 2)
    truth = np.mod(np.arctan2(-dy, dx) + np.pi / 2, np.pi)[E:-E, E:-E]
    rate = (2 * kk * np.hypot(dx, dy))[E:-E, E:-E]  # rad/px
    out = {}
    maps = {}
    for sigma in [0.0, 0.8]:
        rng = np.random.default_rng(7)
        z = np.exp(1j * (psi0 + sigma * rng.standard_normal(psi0.shape)))
        out[str(sigma)] = {}
        for label, model, idw, *_ in CONFIGS:
            sec, q0, h0, q, w, h = run(z, model, idw)
            err = axial_err(SCREEN[model][q], truth)
            band = {f"{lo}-{hi}": stats(err[(rate >= lo) & (rate < hi)]) for lo, hi in [(0, 0.3), (0.3, 0.6), (0.6, 0.9)]}
            out[str(sigma)][label] = {**stats(err), "by_rate": band, "omni_rate": float((w == M).mean())}
            if sigma == 0.8 and idw == ("doubled" if model == "vieira" else "literal"):
                maps[model] = err
    numbers["circular"] = {"size": n, "k": kk, "max_rate": float(rate.max()), "results": out}

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.3))
    cmap = ListedColormap(SEQ)
    for ax, model in zip(axes, ["vieira", "lee"]):
        im = ax.imshow(np.degrees(maps[model]), cmap=cmap, vmin=0, vmax=45)
        ax.set_title(f"{model} (default IDW): |q* - true direction|", color=TEXT, fontsize=10)
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
    cb = fig.colorbar(im, ax=axes, shrink=0.85)
    cb.set_label("angular error (deg, clipped at 45)")
    fig.suptitle("Circular fringes psi = 0.0025 r^2, sigma = 0.8 rad (fringe rate grows outwards)", color=TEXT)
    fig.savefig(OUT / "circular_error.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Real data: phi_raster_noisy and a swiss_alps crop
# ---------------------------------------------------------------------------
def real_study():
    with h5py.File(ROOT / "inputs" / "phi_raster_noisy.h5") as f:
        psi = f["data"][()].astype(np.float64)
    with h5py.File(ROOT / "inputs" / "swiss_alps.h5") as f:
        d = f["science/LSAR/RIFG/swaths/frequencyA/interferogram/HH/wrappedInterferogram"]
        r0, c0 = 4000, 5000
        alps = d[r0:r0 + 1024, c0:c0 + 1024]
    numbers["real"] = {"alps_crop": [4000, 5000, 1024]}
    cases = {"phi_raster_noisy": np.exp(1j * psi), "swiss_alps": alps}
    maps = {}
    for name, z in cases.items():
        r = {}
        dirs = {}
        for label, model, idw, *_ in CONFIGS:
            sec, q0, h0, q, w, h = run(z, model, idw)
            dirs[label] = SCREEN[model][q]
            r[label] = {"omni_rate": float((w == M).mean()), "mean_h": float(h.mean()),
                        "idw_changed": float((q != q0).mean())}
            if name == "phi_raster_noisy":
                maps[label] = (SCREEN[model][q], w == M)
        dv, dl = dirs[CONFIGS[0][0]], dirs[CONFIGS[2][0]]
        r["agreement_defaults"] = {"same": float((axial_err(dv, dl) < 1e-9).mean()),
                                   "within_one_step": float((axial_err(dv, dl) <= np.pi / 20 + 1e-9).mean()),
                                   "mean_diff_deg": float(np.degrees(axial_err(dv, dl).mean()))}
        numbers["real"][name] = r

    fig, axes = plt.subplots(1, 4, figsize=(17, 4.4), layout="constrained")
    axes[0].imshow(psi, cmap="twilight", vmin=-np.pi, vmax=np.pi)
    axes[0].set_title("input phase (phi_raster_noisy)", color=TEXT, fontsize=10)
    for ax, (label, _, _, *_) in zip(axes[1:3], [CONFIGS[0], CONFIGS[2]]):
        a, om = maps[label]
        im = ax.imshow(np.degrees(a), cmap="twilight", vmin=0, vmax=180)
        ax.set_title(f"q*: {label.replace(' (default)', '')}", color=TEXT, fontsize=10)
    diff = np.degrees(axial_err(maps[CONFIGS[0][0]][0], maps[CONFIGS[2][0]][0]))
    im2 = axes[3].imshow(diff, cmap=ListedColormap(SEQ), vmin=0, vmax=45)
    axes[3].set_title("|vieira - lee| (deg, clipped at 45)", color=TEXT, fontsize=10)
    for ax in axes:
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im, ax=axes[1:3], shrink=0.8, label="direction on screen (deg, cyclic)")
    fig.colorbar(im2, ax=axes[3], shrink=0.8)
    fig.savefig(OUT / "phi_raster_directions.png")
    plt.close(fig)


if __name__ == "__main__":
    windows_figure()
    plane_study()
    circular_study()
    real_study()
    (OUT / "numbers.json").write_text(json.dumps(numbers, indent=1))
    print(json.dumps(numbers, indent=1))
