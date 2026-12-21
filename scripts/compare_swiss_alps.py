"""Noisy vs. Lee 2020 windows vs. vieira windows on the real ``swiss_alps`` interferogram.

Runs the full refined filter (``filter.lee2020_filter``: revision, window selection, sigma range,
MMSE) twice on the same NISAR L-band crop, once with the paper's windows (``model="lee"``, 11x11,
literal IDW) and once with vieira's (default 9x9, doubled-angle IDW). Everything else is the
same: defaults (variant ``complex``, revised centre), the coherence raster as :math:`|\\rho|`,
L = 30 looks (6 x 5) and ``same=True`` so all three maps cover the same pixels.

No truth exists for real data, so the comparison uses:

* **residues**: non-zero 2x2 loop integrals of the wrapped phase (fewer is smoother);
* **pseudo-coherence** (Lee 2020 eq. 12): mean magnitude of the 3x3 average of
  :math:`e^{j\\hat\\psi}` (closer to 1 is smoother);
* **mean b**: the MMSE weight (0 = local mean, 1 = pixel kept);
* **agreement**: :math:`|\\mathrm{wrap}(\\hat\\psi_{lee} - \\hat\\psi_{vieira})|` (median, share > 0.1 rad),
  and how much each filter moved the input phase.

Usage (from the repo root, with ``binds/python/.env`` active)::

    python scripts/compare_swiss_alps.py                       # 2048^2 crop at (3500, 4500)
    python scripts/compare_swiss_alps.py --row 0 --col 0 --size 4096
    python scripts/compare_swiss_alps.py --full                # whole image (~3 GB RAM per filter)
    python scripts/compare_swiss_alps.py --device cpu          # f64 CPU instead of the GPU
    python scripts/compare_swiss_alps.py --local-coherence     # |rho| from the chosen window

Writes ``docs/swiss_alps_comparison/{overview,zoom,differences}.png`` and ``numbers.json``.
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

import insar_phase_filter as filter

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "inputs" / "swiss_alps.h5"
GROUP = "science/LSAR/RIFG/swaths/frequencyA/interferogram/HH"
OUT = ROOT / "docs" / "swiss_alps_comparison"

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.grid": False, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 110, "savefig.bbox": "tight",
})


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def residues(psi):
    """Number of non-zero 2x2 loop integrals of the wrapped phase."""
    d1 = wrap(psi[:-1, 1:] - psi[:-1, :-1])
    d2 = wrap(psi[1:, 1:] - psi[:-1, 1:])
    d3 = wrap(psi[1:, :-1] - psi[1:, 1:])
    d4 = wrap(psi[:-1, :-1] - psi[1:, :-1])
    return int((np.abs(d1 + d2 + d3 + d4) > np.pi).sum())


def pseudo_coherence(psi, k=3):
    """Lee 2020 eq. 12: mean |3x3 average of e^{j psi}|."""
    u = np.exp(1j * psi)
    c = np.cumsum(np.cumsum(np.pad(u, ((1, 0), (1, 0))), 0), 1)
    s = c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]
    return float((np.abs(s) / (k * k)).mean())


def load(args):
    with h5py.File(DATA) as f:
        g = f[GROUP]
        rows, cols = g["wrappedInterferogram"].shape
        if args.full:
            r0, c0, h, w = 0, 0, rows, cols
        else:
            r0, c0 = min(args.row, rows - 1), min(args.col, cols - 1)
            h, w = min(args.size, rows - r0), min(args.size, cols - c0)
        z = g["wrappedInterferogram"][r0:r0 + h, c0:c0 + w].astype(np.complex64)
        coh = g["coherenceMagnitude"][r0:r0 + h, c0:c0 + w].astype(np.float64)
    # NaN / invalid samples (outside the swath) become 0, which the filter maps to phase 0
    bad = ~np.isfinite(z)
    z[bad] = 0
    coh[~np.isfinite(coh)] = 0
    return z, coh, (r0, c0, h, w), int(bad.sum())


def run(z, noise, coh, model, device):
    kw = dict(model=model, coherence=coh, device=device, same=True)
    small = np.ascontiguousarray(z[:64, :64])
    filter.lee2020_filter(small, noise, **{**kw, "coherence": None if coh is None else np.ascontiguousarray(coh[:64, :64])})  # warm-up
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        t = time.perf_counter()
        phase, b, rho, count = filter.lee2020_filter(z, noise, **kw)
        secs = time.perf_counter() - t
    used = "cpu (gpu fallback)" if any(issubclass(x.category, RuntimeWarning) for x in w) else device
    return phase, b, secs, used


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--row", type=int, default=3500)
    p.add_argument("--col", type=int, default=4500)
    p.add_argument("--size", type=int, default=2048, help="side of the square crop")
    p.add_argument("--full", action="store_true", help="whole image (ignores row/col/size)")
    p.add_argument("--zoom", type=int, default=256, help="side of the zoomed window (centre of the crop)")
    p.add_argument("--looks", type=float, default=30.0, help="number of looks L (NISAR RIFG: 6 x 5)")
    p.add_argument("--device", default="gpu", choices=["gpu", "cpu", "single"])
    p.add_argument("--local-coherence", action="store_true", help="|rho| from the window instead of the raster")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    z, coh, (r0, c0, h, w), nbad = load(args)
    print(f"crop rows {r0}:{r0 + h}, cols {c0}:{c0 + w} ({h} x {w}), {nbad} invalid samples")
    noise = filter.NoiseStats(args.looks)
    raster = None if args.local_coherence else coh

    noisy = np.angle(z).astype(np.float64)
    maps, stats = {"noisy": noisy}, {}
    stats["noisy"] = {"residues": residues(noisy), "pseudo_coherence": pseudo_coherence(noisy)}
    for name, model in [("lee", "lee"), ("vieira", "vieira")]:
        phase, b, secs, used = run(z, noise, raster, model, args.device)
        maps[name] = phase
        moved = np.abs(wrap(phase - noisy))
        stats[name] = {"residues": residues(phase), "pseudo_coherence": pseudo_coherence(phase),
                       "mean_b": float(b.mean()), "seconds": secs, "device": used,
                       "median_change_rad": float(np.median(moved))}
    diff = np.abs(wrap(maps["lee"] - maps["vieira"]))
    agreement = {"median_rad": float(np.median(diff)), "p95_rad": float(np.quantile(diff, 0.95)),
                 "share_over_0.1_rad": float((diff > 0.1).mean()), "share_over_1_rad": float((diff > 1.0).mean())}

    # ---- report ---------------------------------------------------------------------------
    n0 = stats["noisy"]["residues"]
    print(f"\n{'':8} {'residues':>10} {'vs noisy':>9} {'pseudo-coh':>11} {'mean b':>7} {'time':>9}  device")
    for k, s in stats.items():
        extra = f"{s['mean_b']:7.3f} {s['seconds']:8.3f}s  {s['device']}" if "mean_b" in s else ""
        print(f"{k:8} {s['residues']:10d} {s['residues'] / max(n0, 1):9.3%} {s['pseudo_coherence']:11.4f} {extra}")
    print(f"\nlee vs vieira |wrap(diff)|: median {agreement['median_rad']:.4f} rad, 95 % {agreement['p95_rad']:.3f} rad, "
          f"> 0.1 rad {agreement['share_over_0.1_rad']:.2%}, > 1 rad {agreement['share_over_1_rad']:.2%}")
    json.dump({"crop": [r0, c0, h, w], "invalid_samples": nbad, "looks": args.looks,
               "coherence": "window" if args.local_coherence else "raster",
               "mean_coherence": float(coh.mean()), "stats": stats, "lee_vs_vieira": agreement},
              open(OUT / "numbers.json", "w"), indent=2)

    # ---- figures ---------------------------------------------------------------------------
    step = max(1, max(h, w) // 2048)  # decimate very large crops for display only
    titles = {k: f"{k}  ({stats[k]['residues']:,} residues)" for k in maps}

    def panel(ax, a, title, **kw):
        im = ax.imshow(a, interpolation="nearest", **kw)
        ax.set_title(title, color=TEXT, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        return im

    fig, axes = plt.subplots(1, 3, figsize=(18, 6.4), layout="constrained")
    for ax, k in zip(axes, maps):
        im = panel(ax, maps[k][::step, ::step], titles[k], cmap="twilight", vmin=-np.pi, vmax=np.pi)
    fig.colorbar(im, ax=axes, shrink=0.8, label="phase (rad)")
    fig.suptitle(f"swiss_alps rows {r0}:{r0 + h}, cols {c0}:{c0 + w}" + (f" (shown every {step} px)" if step > 1 else ""), color=TEXT)
    fig.savefig(OUT / "overview.png")
    plt.close(fig)

    zs = min(args.zoom, h, w)
    zr, zc = (h - zs) // 2, (w - zs) // 2
    s = (slice(zr, zr + zs), slice(zc, zc + zs))
    fig, axes = plt.subplots(1, 4, figsize=(22, 5.6), layout="constrained")
    panel(axes[0], coh[s], "coherence |rho|", cmap=ListedColormap(SEQ), vmin=0, vmax=1)
    for ax, k in zip(axes[1:], maps):
        im = panel(ax, maps[k][s], k, cmap="twilight", vmin=-np.pi, vmax=np.pi)
    fig.colorbar(im, ax=axes[1:], shrink=0.8, label="phase (rad)")
    fig.suptitle(f"zoom {zs}^2 at crop ({zr}, {zc})", color=TEXT)
    fig.savefig(OUT / "zoom.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), layout="constrained")
    for ax, (t, a) in zip(axes, [("|wrap(lee - noisy)|", np.abs(wrap(maps["lee"] - noisy))),
                                 ("|wrap(vieira - noisy)|", np.abs(wrap(maps["vieira"] - noisy))),
                                 ("|wrap(lee - vieira)|", diff)]):
        im = panel(ax, a[::step, ::step], t, cmap=ListedColormap(SEQ), vmin=0, vmax=np.pi / 2)
    fig.colorbar(im, ax=axes, shrink=0.8, label="rad (clipped at pi/2)")
    fig.savefig(OUT / "differences.png")
    plt.close(fig)
    print(f"\nwrote {OUT.relative_to(ROOT)}/overview.png, zoom.png, differences.png, numbers.json")


if __name__ == "__main__":
    main()
