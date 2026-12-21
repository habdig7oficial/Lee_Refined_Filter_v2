#!/usr/bin/env python3
r"""model::vieira (11x11 and 9x9) vs model::lee (Lee et al., 2020 windows), up to the window selection.

Run from the repository root after `maturin develop --release` (binds/python):

    binds/python/.env/bin/python scripts/compare_models.py

Writes figures to ``docs/model_comparison/`` and prints every number used in
``model_comparison.md`` (also saved as ``docs/model_comparison/numbers.json``).

Configurations: each window set with its default IDW (vieira: doubled angle, lee: literal eq. 9)
and with the other one. All runs use ``device="cpu"`` (f64, bit-identical to ``"single"``).

Window sets:

* ``vieira11``: ``MaskList(11)``, m = 20 directional windows, IDW over 11x11, margin e = 5;
* ``vieira9``: ``MaskList(9)``, m = 16, IDW over 9x9, e = 4. Its premask sectors are 9x9, the
  same size as the paper's preprocessing windows (Fig. 1), so it is the like-for-like size;
* ``lee``: the paper's windows, m = 20, 9x9 preprocessing windows, 11x11 directional, e = 5.

The 9x9 output is 2 pixels larger in each dimension; every output is cropped to the common
interior (margin 5) so all maps are compared on the same pixels.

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

import insar_phase_filter as filter

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "model_comparison"
OUT.mkdir(parents=True, exist_ok=True)

# Palette (reference instance of the dataviz skill): hue = model, line style = IDW mode.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # categorical slots 1-3 (validated all-pairs)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "figure.dpi": 110, "savefig.bbox": "tight",
})

VIEIRA, VIEIRA9, LEE = filter.MaskList(11), filter.MaskList(9), filter.LeeWindows()
M = 20  # windows of vieira11 and lee
# key -> (sar_filter keyword arguments, window object, m, margin e)
SETS = {"vieira11": ({"model": "vieira", "size": 11}, VIEIRA, 20, 5),
        "vieira9": ({"model": "vieira", "size": 9}, VIEIRA9, 16, 4),
        "lee": ({"model": "lee", "size": 11}, LEE, 20, 5)}
SCREEN = {k: np.array([w.screen_angle(q) for q in range(m)]) for k, (_, w, m, _) in SETS.items()}
NUM = {k: m for k, (_, _, m, _) in SETS.items()}
CONFIGS = [  # (label, window set, idw, colour, linestyle)
    ("vieira 11x11, doubled (default)", "vieira11", "doubled", BLUE, "-"),
    ("vieira 11x11, literal", "vieira11", "literal", BLUE, "--"),
    ("vieira 9x9, doubled (default)", "vieira9", "doubled", AQUA, "-"),
    ("vieira 9x9, literal", "vieira9", "literal", AQUA, "--"),
    ("lee, literal (default)", "lee", "literal", ORANGE, "-"),
    ("lee, doubled", "lee", "doubled", ORANGE, "--"),
]
DEFAULTS = {"vieira11": CONFIGS[0][0], "vieira9": CONFIGS[2][0], "lee": CONFIGS[4][0]}
E = 5  # common margin: every output is cropped to this interior
numbers: dict = {}


def run(z, key, idw):
    """The 6 maps of ``sar_filter``, cropped to the common interior (margin ``E``)."""
    kw, _, _, e = SETS[key]
    out = filter.sar_filter(np.ascontiguousarray(z, dtype=np.complex64), idw=idw, device="cpu", **kw)
    c = E - e
    return tuple(a[c:a.shape[0] - c, c:a.shape[1] - c] if c else a for a in out)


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
    # Preprocessing (coarse) windows: lee Fig. 1 (9x9) vs vieira premask sectors (9x9 and 11x11).
    # On screen lee s points like vieira 3 - s (same mirror as the directional windows).
    pre_rows = []
    fig, axes = plt.subplots(2, 4, figsize=(10, 6.9))
    for s in range(4):
        sv = 3 - s
        a = grid(LEE.pre_window(s), 11)
        row = {"s_lee": s, "s_vieira": sv, "n_lee": int(a.sum())}
        for r, (key, w) in enumerate([("vieira9", VIEIRA9), ("vieira11", VIEIRA)]):
            b = grid(w.pre_window(sv), 11)
            j = (a & b).sum() / (a | b).sum()
            row[f"n_{key}"], row[f"jaccard_{key}"] = int(b.sum()), float(j)
            ax = axes[r, s]
            img = np.full((11, 11, 3), 1.0)
            img[a & b] = matplotlib.colors.to_rgb("#4d4d4d")
            img[a & ~b] = matplotlib.colors.to_rgb(ORANGE)
            img[~a & b] = matplotlib.colors.to_rgb(AQUA if key == "vieira9" else BLUE)
            ax.imshow(img, interpolation="nearest")
            ax.set_xticks(np.arange(-0.5, 11), minor=True)
            ax.set_yticks(np.arange(-0.5, 11), minor=True)
            ax.grid(which="minor", color="#d0d0d0", linewidth=0.5)
            ax.grid(which="major", visible=False)
            ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
            ax.set_title(f"lee {s} / {key} {sv}   J = {j:.2f}", fontsize=8.5, color=TEXT)
        pre_rows.append(row)
    fig.legend(handles=[Patch(color="#4d4d4d", label="both"), Patch(color=ORANGE, label="lee only (none)"),
                        Patch(color=AQUA, label="vieira 9x9 only"), Patch(color=BLUE, label="vieira 11x11 only")],
               loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Preprocessing windows: lee s (paper, Fig. 1) vs vieira premask sector 3 - s", color=TEXT)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96), h_pad=2.0)
    fig.savefig(OUT / "pre_windows_overlap.png")
    plt.close(fig)
    numbers["windows"] = {
        "per_window": rows, "mean_jaccard": float(np.mean(jac)), "min_jaccard": float(np.min(jac)),
        "pre": pre_rows,
        "directional_points": {k: [w.len(q) for q in range(m)] for k, (_, w, m, _) in SETS.items()},
        "omni_points": {k: w.len(m) for k, (_, w, m, _) in SETS.items()},
        "lee_union": LEE.union_len}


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
            for label, key, idw, *_ in CONFIGS:
                sec, q0, h0, qs_, w, h = run(z, key, idw)
                err = axial_err(SCREEN[key][qs_], phi)
                res[label][s].append(err.mean())
                pooled[label][s].append(err.ravel())
                omni[label][s].append((w == NUM[key]).mean())
                hsel[label][s].append(h.mean())
                qs[label] = SCREEN[key][qs_]
            agree[s].append((axial_err(qs[DEFAULTS["vieira11"]], qs[DEFAULTS["lee"]]) < 1e-9).mean())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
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
    for y, txt in [(4.5, "half step, m = 20 (4.5 deg)"), (5.625, "half step, m = 16 (5.6 deg)")]:
        ax.axhline(y, color=TEXT2, lw=1, ls=":")
        ax.text(sigmas[-1], y + 0.25, txt, color=TEXT2, fontsize=8, ha="right")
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
        for label, key, idw, *_ in CONFIGS:
            sec, q0, h0, q, w, h = run(z, key, idw)
            err = axial_err(SCREEN[key][q], truth)
            band = {f"{lo}-{hi}": stats(err[(rate >= lo) & (rate < hi)]) for lo, hi in [(0, 0.3), (0.3, 0.6), (0.6, 0.9)]}
            out[str(sigma)][label] = {**stats(err), "by_rate": band, "omni_rate": float((w == NUM[key]).mean())}
            if sigma == 0.8 and label == DEFAULTS[key]:
                maps[key] = err
    numbers["circular"] = {"size": n, "k": kk, "max_rate": float(rate.max()), "results": out}

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    cmap = ListedColormap(SEQ)
    for ax, key in zip(axes, ["vieira11", "vieira9", "lee"]):
        im = ax.imshow(np.degrees(maps[key]), cmap=cmap, vmin=0, vmax=45)
        ax.set_title(f"{key} (default IDW): |q* - true direction|", color=TEXT, fontsize=10)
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
        for label, key, idw, *_ in CONFIGS:
            sec, q0, h0, q, w, h = run(z, key, idw)
            dirs[label] = SCREEN[key][q]
            r[label] = {"omni_rate": float((w == NUM[key]).mean()), "mean_h": float(h.mean()),
                        "idw_changed": float((q != q0).mean())}
            if name == "phi_raster_noisy":
                maps[label] = (SCREEN[key][q], w == NUM[key])
        r["agreement_defaults"] = {}
        for a, b in [("vieira11", "lee"), ("vieira9", "lee"), ("vieira11", "vieira9")]:
            d = axial_err(dirs[DEFAULTS[a]], dirs[DEFAULTS[b]])
            r["agreement_defaults"][f"{a}~{b}"] = {
                "same": float((d < 1e-9).mean()), "within_one_step": float((d <= np.pi / 20 + 1e-9).mean()),
                "within_11deg": float((d <= np.pi / 16 + 1e-9).mean()), "mean_diff_deg": float(np.degrees(d.mean()))}
        numbers["real"][name] = r

    fig, axes = plt.subplots(2, 4, figsize=(17, 8.4), layout="constrained")
    axes[0, 0].imshow(psi[E:-E, E:-E], cmap="twilight", vmin=-np.pi, vmax=np.pi)
    axes[0, 0].set_title("input phase (phi_raster_noisy, common interior)", color=TEXT, fontsize=10)
    for ax, key in zip(axes[0, 1:], ["vieira11", "vieira9", "lee"]):
        label = DEFAULTS[key]
        im = ax.imshow(np.degrees(maps[label][0]), cmap="twilight", vmin=0, vmax=180)
        ax.set_title(f"q*: {label.replace(' (default)', '')}", color=TEXT, fontsize=10)
    for ax, (ka, kb) in zip(axes[1, 1:], [("vieira11", "lee"), ("vieira9", "lee"), ("vieira11", "vieira9")]):
        diff = np.degrees(axial_err(maps[DEFAULTS[ka]][0], maps[DEFAULTS[kb]][0]))
        im2 = ax.imshow(diff, cmap=ListedColormap(SEQ), vmin=0, vmax=45)
        ax.set_title(f"|{ka} - {kb}| (deg, clipped at 45)", color=TEXT, fontsize=10)
    axes[1, 0].set_visible(False)
    for ax in axes.flat:
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im, ax=axes[0, 1:], shrink=0.8, label="direction on screen (deg, cyclic)")
    fig.colorbar(im2, ax=axes[1, 1:], shrink=0.8, label="difference (deg)")
    fig.savefig(OUT / "phi_raster_directions.png")
    plt.close(fig)


if __name__ == "__main__":
    windows_figure()
    plane_study()
    circular_study()
    real_study()
    (OUT / "numbers.json").write_text(json.dumps(numbers, indent=1))
    print(json.dumps(numbers, indent=1))
