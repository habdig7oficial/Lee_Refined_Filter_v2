#!/usr/bin/env python3
r"""Which strip width :math:`w` is best for vieira's directional windows?

Vieira's window :math:`q` is the strip :math:`|x\sin\theta_q - y\cos\theta_q| \le w/2` inside the
:math:`N \times N` square; the default is :math:`w = 3` (half-width 1.5). This script runs the full
filter (``filter.lee2020_filter``, defaults otherwise: complex variant, revised centre) for every
compiled width (``filter.MaskList.supported_widths``: 1.0 ... 5.0) and :math:`N \in \{9, 11\}`.

What :math:`w` changes: only the strip the MMSE stage averages over (``width=`` fixes it; the
default, ``width=None``, is the adaptive width calibrated by ``adaptive_width.py``). The window
selection (premask, IDW, strip vs. :math:`\Omega`) always uses the :math:`w = 3` strips.
(Before the adaptive width, ``width=`` also changed the selection's strips; the numbers in
``docs/strip_width/`` were regenerated with the current meaning.)

1. **Simulation (known truth, the main criterion).** The surfaces and noise model of
   ``lee2020_validate.py`` ("gentle" and "steep" fringes, :math:`|\rho| \in \{0.3, 0.5, 0.7, 0.9\}`,
   :math:`L \in \{1, 4\}`), true :math:`|\rho|` raster, ``--seeds`` noise realisations each.
   Metrics: RMS of :math:`\operatorname{wrap}(\hat\psi - \varphi)` (degrees) and residues.
2. **Real data** (``swiss_alps`` crop, L = 30, coherence raster): residues and pseudo-coherence.
   No truth: both also reward over-smoothing, so they are a sanity check, not the ranking.
3. **Speed:** GPU and CPU time per width on the real crop.

Usage (repo root, ``binds/python/.env`` active)::

    python scripts/strip_width_study.py              # GPU, 2 seeds, 512^2 simulations
    python scripts/strip_width_study.py --seeds 4 --device cpu

Writes ``docs/strip_width/{simulation,real}.png`` and ``numbers.json``, and prints the ranking.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import insar_phase_filter as filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lee2020_validate import TRUTHS, pseudo_coherence, residues, simulate, truth, wrap  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "strip_width"
GROUP = "science/LSAR/RIFG/swaths/frequencyA/interferogram/HH"

RHOS = [0.3, 0.5, 0.7, 0.9]
LOOKS = [1, 4]
SIZES = [9, 11]
DEFAULT_W = 3.0
E = 5  # score every configuration on the same interior (11x11 margin)

TEXT, TEXT2 = "#191919", "#666666"
SEQ4 = ["#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"]  # |rho| 0.3 .. 0.9, light to dark
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "figure.dpi": 110, "savefig.bbox": "tight",
})


def interior(a, margin):
    """Crop an output with window margin ``margin`` to the common interior (margin E)."""
    c = E - margin
    return a[c:a.shape[0] - c, c:a.shape[1] - c] if c else a


def run(z, noise, size, width, device, coherence=None):
    t = time.perf_counter()
    phase = filter.lee2020_filter(z, noise, coherence=coherence, model="vieira", size=size, width=width,
                                  device=device)[0]
    return interior(phase, size // 2), time.perf_counter() - t


def simulation(widths, seeds, n, device):
    res = []  # one row per (truth, rho, L, seed, size, width)
    for tname, scale in TRUTHS.items():
        phi = truth(n, scale=scale)
        phi_c = interior(phi, 0)
        for looks in LOOKS:
            noise = filter.NoiseStats(float(looks))
            for rho in RHOS:
                coh = np.full(phi.shape, rho)
                for seed in range(seeds):
                    z = simulate(phi, rho, looks, seed=1000 * seed + int(100 * rho) + looks)
                    for size in SIZES:
                        for w in widths:
                            est, _ = run(z, noise, size, w, device, coh)
                            d = wrap(est - phi_c)
                            res.append(dict(truth=tname, rho=rho, looks=looks, seed=seed, size=size, width=w,
                                            rms_deg=float(np.degrees(np.sqrt((d * d).mean()))),
                                            residues=residues(est)))
                print(f"  {tname} L={looks} rho={rho} done", flush=True)
    return res


def summarise(res, widths):
    """Mean over seeds per case, then per width: mean RMS ratio to w = 3 and number of wins."""
    cases = sorted({(r["truth"], r["rho"], r["looks"], r["size"]) for r in res})
    table = {}
    for case in cases:
        rows = [r for r in res if (r["truth"], r["rho"], r["looks"], r["size"]) == case]
        table[case] = {w: (np.mean([r["rms_deg"] for r in rows if r["width"] == w]),
                           np.mean([r["residues"] for r in rows if r["width"] == w])) for w in widths}
    summary = {}
    for size in SIZES:
        for tname in TRUTHS:
            sel = [c for c in cases if c[3] == size and c[0] == tname]
            ratio = {w: float(np.mean([table[c][w][0] / table[c][DEFAULT_W][0] for c in sel])) for w in widths}
            wins = {w: sum(min(widths, key=lambda v: table[c][v][0]) == w for c in sel) for w in widths}
            summary[f"{size}x{size} {tname}"] = {"rms_ratio_to_w3": ratio, "best_count": wins,
                                                 "best_per_case": {f"L={c[2]} rho={c[1]}": min(widths, key=lambda v: table[c][v][0]) for c in sel}}
    return table, summary


def real(widths, device, args):
    with h5py.File(ROOT / "inputs" / "swiss_alps.h5") as f:
        g = f[GROUP]
        r0, c0, n = args.row, args.col, args.size
        z = np.ascontiguousarray(g["wrappedInterferogram"][r0:r0 + n, c0:c0 + n].astype(np.complex64))
        coh = np.ascontiguousarray(g["coherenceMagnitude"][r0:r0 + n, c0:c0 + n].astype(np.float64))
    z[~np.isfinite(z)] = 0
    coh[~np.isfinite(coh)] = 0
    noise = filter.NoiseStats(30.0)
    noisy = interior(np.angle(z).astype(np.float64), 0)
    out = {"crop": [r0, c0, n], "noisy": {"residues": residues(noisy), "pseudo_coherence": pseudo_coherence(noisy)}}
    for size in SIZES:
        for w in widths:
            times = {}
            for dev in dict.fromkeys([device, "gpu", "cpu"]):
                run(z[:64, :64].copy(), noise, size, w, dev, coh[:64, :64].copy())  # warm-up
                ts = []
                for _ in range(args.repeats):
                    est, t = run(z, noise, size, w, dev, coh)
                    ts.append(t)
                times[dev] = float(np.median(ts))
            out[f"{size}x{size} w={w}"] = {"residues": residues(est), "pseudo_coherence": pseudo_coherence(est),
                                           "median_change_rad": float(np.median(np.abs(wrap(est - noisy)))),
                                           "seconds": times}
    return out


def figures(table, realres, widths):
    fig, axes = plt.subplots(2, 4, figsize=(18, 8), layout="constrained", sharex=True)
    for col, (tname, looks) in enumerate([(t, l) for t in TRUTHS for l in LOOKS]):
        for row, size in enumerate(SIZES):
            ax = axes[row, col]
            for rho, color in zip(RHOS, SEQ4):
                y = [table[(tname, rho, looks, size)][w][0] for w in widths]
                ax.plot(widths, y, color=color, marker="o", markersize=4, label=f"|rho| = {rho}")
                k = int(np.argmin(y))
                ax.plot(widths[k], y[k], marker="o", markersize=9, markerfacecolor="none", color=TEXT)
            ax.axvline(DEFAULT_W, color=TEXT2, linestyle=":", linewidth=1.2)
            ax.set_yscale("log")
            ax.set_title(f"{size}x{size}, {tname}, L = {looks}", color=TEXT, fontsize=10)
            if col == 0:
                ax.set_ylabel("RMS error (deg)")
            if row == 1:
                ax.set_xlabel("strip width w")
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle("Filtered-phase RMS error vs strip width (circle: best width; dotted: default w = 3)", color=TEXT)
    fig.savefig(OUT / "simulation.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), layout="constrained")
    styles = {9: ("#1757ac", "-"), 11: ("#f47230", "--")}
    for size in SIZES:
        color, ls = styles[size]
        rows = [realres[f"{size}x{size} w={w}"] for w in widths]
        axes[0].plot(widths, [r["residues"] for r in rows], color=color, linestyle=ls, marker="o", markersize=4, label=f"{size}x{size}")
        axes[1].plot(widths, [r["pseudo_coherence"] for r in rows], color=color, linestyle=ls, marker="o", markersize=4, label=f"{size}x{size}")
        for dev, mk in (("gpu", "o"), ("cpu", "s")):
            axes[2].plot(widths, [1e3 * r["seconds"][dev] for r in rows], color=color, linestyle=ls, marker=mk, markersize=4, label=f"{size}x{size} {dev}")
    for ax, t in zip(axes, ["residues (swiss_alps crop)", "pseudo-coherence (eq. 12)", "time per run (ms, median)"]):
        ax.axvline(DEFAULT_W, color=TEXT2, linestyle=":", linewidth=1.2)
        ax.set_title(t, color=TEXT, fontsize=10)
        ax.set_xlabel("strip width w")
        ax.legend(fontsize=8, frameon=False)
    axes[2].set_yscale("log")
    fig.savefig(OUT / "real.png")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Strip-width study for vieira's windows")
    p.add_argument("--seeds", type=int, default=2, help="noise realisations per simulated case")
    p.add_argument("--n", type=int, default=512, help="side of the simulated images")
    p.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
    p.add_argument("--row", type=int, default=3500)
    p.add_argument("--col", type=int, default=4500)
    p.add_argument("--size", type=int, default=2048, help="side of the swiss_alps crop")
    p.add_argument("--repeats", type=int, default=5, help="timed runs per width and device")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    widths = filter.MaskList.supported_widths(9)
    assert widths == filter.MaskList.supported_widths(11)

    points = {f"{s}x{s}": {str(w): float(np.mean([filter.MaskList(s, w).len(q) for q in range(filter.MaskList(s, w).num_windows())]))
                           for w in widths} for s in SIZES}
    print("simulation ...")
    res = simulation(widths, args.seeds, args.n, args.device)
    table, summary = summarise(res, widths)
    print("real data ...")
    realres = real(widths, args.device, args)
    figures(table, realres, widths)

    print("\nMean RMS error relative to w = 3 (simulation; < 1 is better), and cases won:")
    print(f"{'':16}" + "".join(f"{w:>7}" for w in widths))
    for k, s in summary.items():
        print(f"{k:16}" + "".join(f"{s['rms_ratio_to_w3'][w]:7.3f}" for w in widths))
        print(f"{'  wins':16}" + "".join(f"{s['best_count'][w]:7d}" for w in widths))
    print("\nswiss_alps:", f"noisy residues {realres['noisy']['residues']}")
    for size in SIZES:
        for w in widths:
            r = realres[f"{size}x{size} w={w}"]
            print(f"  {size}x{size} w={w}: residues {r['residues']:6d}  pseudo-coh {r['pseudo_coherence']:.4f}  "
                  + "  ".join(f"{d} {1e3 * t:6.1f} ms" for d, t in r["seconds"].items()))
    json.dump({"widths": widths, "mean_points_per_strip": points, "device": args.device, "seeds": args.seeds,
               "n": args.n, "simulation": res, "summary": summary, "real": realres},
              open(OUT / "numbers.json", "w"), indent=1)
    print(f"\nwrote {OUT.relative_to(ROOT)}/simulation.png, real.png, numbers.json")


if __name__ == "__main__":
    main()
