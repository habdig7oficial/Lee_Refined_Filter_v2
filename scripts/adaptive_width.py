#!/usr/bin/env python3
r"""Calibrate and validate the adaptive MMSE strip width (``lib::model::vieira::adaptive``).

The filter picks, per pixel, the width :math:`w` of vieira's strip
:math:`|x\sin\theta - y\cos\theta| \le w/2` that the MMSE stage averages over, from a table
indexed by the noise limit :math:`\psi_\xi(|\rho|, L)` and the local fringe rate :math:`\hat k`
(``filter.fringe_rate``). The window selection keeps the :math:`w = 3` strips.

``calibrate`` (CPU, f64):
    Simulates interferograms with known phase (the surfaces and noise model of
    ``lee2020_validate.py``) on the *training* surfaces, runs the filter with every fixed width
    (``width=w``), and puts in each :math:`(\psi_\xi, \hat k)` cell the width with the lowest total
    squared error of the filtered phase (w = 3 unless another is better by more than ``--margin``
    or the cell has fewer than ``--min-count`` pixels). Pixels that averaged :math:`\Omega` are
    left out (the width does not apply). Writes ``lib/src/model/vieira/strip_table.rs``;
    rebuild the module afterwards (``maturin develop --release --features gpu``).

``validate`` (needs the rebuilt module):
    Held-out surface, fringe scales, look numbers and coherences not used for calibration:
    RMS error of adaptive vs. fixed w = 3 vs. the best fixed width per case (an oracle), with the
    coherence raster and with the local estimate; then the ``swiss_alps`` crop (residues,
    pseudo-coherence, width map) and the run time (GPU and CPU). Writes ``docs/adaptive_width/``.

Usage (repo root, ``binds/python/.env`` active)::

    python scripts/adaptive_width.py calibrate
    (cd binds/python && maturin develop --release --features gpu)
    python scripts/adaptive_width.py validate
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lee2020_validate import pseudo_coherence, residues, simulate, truth, wrap  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TABLE_RS = ROOT / "lib" / "src" / "model" / "vieira" / "strip_table.rs"
OUT = ROOT / "docs" / "adaptive_width"
SIZES = [9, 11]
E = 5  # common interior

# Bins: psi_xi spans about 0.03 (L = 30, |rho| = 0.99) to 2.83 rad (|rho| = 0); k-hat in rad/px.
PSI_EDGES = [0.08, 0.15, 0.25, 0.4, 0.6, 0.9, 1.3, 1.8, 2.3, 2.65]
K_EDGES = [0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.3, 1.7]

TRAIN = dict(truth_seeds=[0, 1], scales=[0.15, 0.3, 0.6, 1.0, 1.6], looks=[1, 4, 16, 30],
             rhos=[0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95, 0.98])
VALID = dict(truth_seeds=[5], scales=[0.2, 0.45, 0.8, 1.25, 2.0], looks=[1, 2, 4, 9, 30],
             rhos=[0.3, 0.45, 0.6, 0.75, 0.85, 0.93])


def interior(a, size):
    c = E - size // 2
    return a[c:a.shape[0] - c, c:a.shape[1] - c] if c else a


def cell_of(psi, k):
    bp = np.searchsorted(PSI_EDGES, psi, side="right")
    bk = np.searchsorted(K_EDGES, k, side="right")
    return bp * (len(K_EDGES) + 1) + bk


def cases(spec, n):
    for ts in spec["truth_seeds"]:
        for scale in spec["scales"]:
            phi = truth(n, seed=ts, scale=scale)
            for looks in spec["looks"]:
                for rho in spec["rhos"]:
                    z = simulate(phi, rho, looks, seed=10_000 * ts + int(1000 * scale) + 37 * looks + int(100 * rho))
                    yield dict(truth_seed=ts, scale=scale, looks=looks, rho=rho), phi, z


# --------------------------------------------------------------------------------------------
def calibrate(args):
    widths = filter.MaskList.supported_widths(9)
    i3 = widths.index(3.0)
    ncell = (len(PSI_EDGES) + 1) * (len(K_EDGES) + 1)
    sums = {s: np.zeros((len(widths), ncell)) for s in SIZES}
    counts = {s: np.zeros(ncell) for s in SIZES}
    t0 = time.time()
    for meta, phi, z in cases(TRAIN, args.n):
        noise = filter.NoiseStats(float(meta["looks"]))
        coh = np.full(phi.shape, meta["rho"])
        for size in SIZES:
            e = size // 2
            k = filter.fringe_rate(z, size)
            pc = phi[e:-e, e:-e]
            base = filter.lee2020_filter(z, noise, coherence=coh, size=size, width=3.0, device="cpu", with_width=True)
            used = base[4] > 0  # strip pixels (Omega: width 0)
            cell = cell_of(noise.psi_xi(base[2].ravel()).reshape(k.shape), k)[used]
            counts[size] += np.bincount(cell, minlength=ncell)
            for wi, w in enumerate(widths):
                est = base[0] if w == 3.0 else filter.lee2020_filter(z, noise, coherence=coh, size=size, width=w, device="cpu")[0]
                err = wrap(est - pc)[used] ** 2
                sums[size][wi] += np.bincount(cell, weights=err, minlength=ncell)
        print(f"  {meta}  {time.time() - t0:.0f} s", flush=True)
    tables, report = {}, {}
    for size in SIZES:
        tab = np.full(ncell, i3, dtype=int)
        for c in range(ncell):
            if counts[size][c] < args.min_count:
                continue
            best = int(np.argmin(sums[size][:, c]))
            if sums[size][best, c] < (1 - args.margin) * sums[size][i3, c]:
                tab[c] = best
        tables[size] = tab
        tot3 = sums[size][i3].sum()
        totad = sum(sums[size][tab[c], c] for c in range(ncell))
        report[size] = {"train_mse_ratio": float(totad / tot3), "cells_used": int((counts[size] >= args.min_count).sum()),
                        "cells_changed": int((tab != i3).sum())}
        print(f"{size}x{size}: training MSE ratio adaptive / w=3 = {totad / tot3:.4f}, cells changed {report[size]['cells_changed']}")
        nk = len(K_EDGES) + 1
        print("   rows: psi_xi bins (low noise first), columns: k-hat bins (slow first); values: width")
        for bp in range(len(PSI_EDGES) + 1):
            print("   " + " ".join(f"{widths[tab[bp * nk + bk]]:4.1f}" for bk in range(nk)))
    fmt = lambda v: ", ".join(str(x) for x in v)
    TABLE_RS.write_text(
        "//! Generated by `scripts/adaptive_width.py calibrate`; do not edit by hand.\n"
        f"//! Training: {json.dumps(TRAIN)}, {args.n}^2 pixels per image, true coherence raster,\n"
        f"//! min count {args.min_count}, margin {args.margin}. Training MSE ratio adaptive / w = 3:\n"
        f"//! 9x9 {report[9]['train_mse_ratio']:.4f}, 11x11 {report[11]['train_mse_ratio']:.4f}.\n"
        "//! Rows: psi_xi bins (low noise first); columns: k-hat bins; values: index into STRIP_WIDTHS.\n\n"
        "/// Bin edges of $\\psi\\_\\xi$ (rad).\n"
        f"pub const PSI_EDGES: [f64; {len(PSI_EDGES)}] = [{fmt(PSI_EDGES)}];\n"
        "/// Bin edges of $\\hat k$ (rad/px).\n"
        f"pub const K_EDGES: [f64; {len(K_EDGES)}] = [{fmt(K_EDGES)}];\n"
        + "".join(
            f"/// Candidate index per cell, ${s} \\times {s}$ windows.\n"
            f"#[rustfmt::skip]\npub const TABLE{s}: [u8; {ncell}] = [\n"
            + "".join("    " + ", ".join(f"{v:2d}" for v in tables[s][r * (len(K_EDGES) + 1):(r + 1) * (len(K_EDGES) + 1)]) + ",\n"
                      for r in range(len(PSI_EDGES) + 1))
            + "];\n" for s in SIZES))
    (OUT / "calibration.json").parent.mkdir(parents=True, exist_ok=True)
    json.dump({"train": TRAIN, "n": args.n, "psi_edges": PSI_EDGES, "k_edges": K_EDGES, "widths": widths,
               "tables": {s: tables[s].tolist() for s in SIZES}, "counts": {s: counts[s].tolist() for s in SIZES},
               "report": report}, open(OUT / "calibration.json", "w"), indent=1)
    print(f"wrote {TABLE_RS.relative_to(ROOT)}; now rebuild the Python module, then run `validate`")


# --------------------------------------------------------------------------------------------
def validate(args):
    import h5py
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    TEXT, TEXT2 = "#191919", "#666666"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                         "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 110, "savefig.bbox": "tight"})
    OUT.mkdir(parents=True, exist_ok=True)
    widths = filter.MaskList.supported_widths(9)
    rows = []
    for meta, phi, z in cases(VALID, args.n):
        noise = filter.NoiseStats(float(meta["looks"]))
        pc = interior(phi, 0)
        for size in SIZES:
            for mode, coh in (("raster", np.full(phi.shape, meta["rho"])), ("local", None)):
                rms = lambda est: float(np.degrees(np.sqrt(np.mean(wrap(interior(est, size) - pc) ** 2))))
                ad = filter.lee2020_filter(z, noise, coherence=coh, size=size, device="cpu", with_width=True)
                fixed = {w: rms(filter.lee2020_filter(z, noise, coherence=coh, size=size, width=w, device="cpu")[0]) for w in widths}
                wmap = ad[4][ad[4] > 0]
                rows.append({**meta, "size": size, "coherence": mode, "adaptive": rms(ad[0]), "w3": fixed[3.0],
                             "oracle": min(fixed.values()), "oracle_width": min(fixed, key=fixed.get),
                             "adaptive_residues": residues(interior(ad[0], size)),
                             "mean_width": float(wmap.mean()) if wmap.size else 0.0})
        print(f"  {meta}", flush=True)

    summary = {}
    for size in SIZES:
        for mode in ("raster", "local"):
            sel = [r for r in rows if r["size"] == size and r["coherence"] == mode]
            ra = np.array([r["adaptive"] / r["w3"] for r in sel])
            ro = np.array([r["oracle"] / r["w3"] for r in sel])
            summary[f"{size}x{size} {mode}"] = {
                "cases": len(sel), "mean_ratio_adaptive": float(ra.mean()), "mean_ratio_oracle": float(ro.mean()),
                "worst_ratio_adaptive": float(ra.max()), "best_ratio_adaptive": float(ra.min()),
                "share_better_than_w3": float((ra < 1).mean()), "share_worse_than_1pct": float((ra > 1.01).mean())}
    print("\nRMS error relative to fixed w = 3 (validation; < 1 is better):")
    for k, s in summary.items():
        print(f"  {k:16} adaptive mean {s['mean_ratio_adaptive']:.4f} (best {s['best_ratio_adaptive']:.3f}, worst {s['worst_ratio_adaptive']:.3f}, "
              f"better in {s['share_better_than_w3']:.0%}, >1% worse in {s['share_worse_than_1pct']:.0%})   oracle {s['mean_ratio_oracle']:.4f}")

    # ---- real data ---------------------------------------------------------------------------
    with h5py.File(ROOT / "inputs" / "swiss_alps.h5") as f:
        g = f["science/LSAR/RIFG/swaths/frequencyA/interferogram/HH"]
        r0, c0, n = 3500, 4500, 2048
        z = np.ascontiguousarray(g["wrappedInterferogram"][r0:r0 + n, c0:c0 + n].astype(np.complex64))
        coh = np.ascontiguousarray(g["coherenceMagnitude"][r0:r0 + n, c0:c0 + n].astype(np.float64))
    noise = filter.NoiseStats(30.0)
    real = {"crop": [r0, c0, n]}
    maps = {}
    for size in SIZES:
        for name, kw in (("adaptive", {}), ("w=3", {"width": 3.0})):
            out = filter.lee2020_filter(z, noise, coherence=coh, size=size, device="gpu", with_width=True, **kw)
            est = interior(out[0], size)
            times = {}
            for dev in ("gpu", "cpu"):
                ts = []
                for _ in range(args.repeats):
                    t = time.perf_counter()
                    filter.lee2020_filter(z, noise, coherence=coh, size=size, device=dev, **kw)
                    ts.append(time.perf_counter() - t)
                times[dev] = float(np.median(ts))
            cpu = filter.lee2020_filter(z, noise, coherence=coh, size=size, device="cpu", **kw)[0]
            d = np.abs(wrap(out[0] - cpu))
            wm = out[4][out[4] > 0]
            real[f"{size}x{size} {name}"] = {
                "residues": residues(est), "pseudo_coherence": pseudo_coherence(est), "seconds": times,
                "gpu_vs_cpu_median_rad": float(np.median(d)), "gpu_vs_cpu_share_over_1e-3": float((d > 1e-3).mean()),
                "width_share": {str(w): float((wm == w).mean()) for w in widths} if name == "adaptive" else None}
            maps[(size, name)] = out
    print("\nswiss_alps (2048^2 crop):")
    for k, v in real.items():
        if k != "crop":
            print(f"  {k:16} residues {v['residues']:6d}  pseudo-coh {v['pseudo_coherence']:.4f}  gpu {1e3 * v['seconds']['gpu']:.1f} ms  "
                  f"cpu {1e3 * v['seconds']['cpu']:.1f} ms  gpu-vs-cpu >1e-3 rad {v['gpu_vs_cpu_share_over_1e-3']:.2e}")

    json.dump({"valid": VALID, "n": args.n, "rows": rows, "summary": summary, "real": real},
              open(OUT / "numbers.json", "w"), indent=1)

    # ---- figures -----------------------------------------------------------------------------
    cal = json.load(open(OUT / "calibration.json"))
    seq = ListedColormap(["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e", "#0b2f61", "#08224a", "#05172f", "#020a17"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), layout="constrained")
    for ax, size in zip(axes, SIZES):
        tab = np.array([widths[i] for i in cal["tables"][str(size)]]).reshape(len(PSI_EDGES) + 1, len(K_EDGES) + 1)
        im = ax.imshow(tab, cmap=seq, vmin=1, vmax=7, origin="lower", aspect="auto")
        for (i, j), v in np.ndenumerate(tab):
            ax.text(j, i, f"{v:g}", ha="center", va="center", fontsize=8, color="white" if v >= 3.5 else TEXT)
        ax.set_xticks(np.arange(len(K_EDGES) + 1) - 0.5 + 1, [f"{e:g}" for e in K_EDGES] + [""], fontsize=8)
        ax.set_yticks(np.arange(len(PSI_EDGES) + 1) - 0.5 + 1, [f"{e:g}" for e in PSI_EDGES] + [""], fontsize=8)
        ax.set_xlabel("fringe rate k-hat (rad/px), bin edges")
        ax.set_ylabel("noise limit psi_xi (rad), bin edges")
        ax.set_title(f"{size}x{size}: strip width per cell", color=TEXT)
    fig.colorbar(im, ax=axes, shrink=0.8, label="strip width w")
    fig.savefig(OUT / "table.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained", sharey=True)
    for ax, size in zip(axes, SIZES):
        for mode, color, mk in (("raster", "#1757ac", "o"), ("local", "#f47230", "s")):
            sel = [r for r in rows if r["size"] == size and r["coherence"] == mode]
            ax.scatter([r["oracle"] / r["w3"] for r in sel], [r["adaptive"] / r["w3"] for r in sel], s=14, color=color, marker=mk,
                       label=f"coherence {mode}", alpha=0.8)
        lo = min(ax.get_xlim()[0], ax.get_ylim()[0])
        ax.plot([lo, 1.05], [lo, 1.05], color=TEXT2, linewidth=1, linestyle=":")
        ax.axhline(1, color=TEXT2, linewidth=1)
        ax.set_xlabel("best fixed width per case / w = 3  (oracle)")
        ax.set_title(f"{size}x{size}: RMS error relative to w = 3, {len(sel)} held-out cases", color=TEXT, fontsize=10)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("adaptive / w = 3")
    fig.savefig(OUT / "validation.png")
    plt.close(fig)

    s = slice(896, 1152)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.6), layout="constrained")
    out = maps[(9, "adaptive")]
    e = 4
    im0 = axes[0].imshow(coh[e:-e, e:-e][s, s], cmap=ListedColormap(["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]), vmin=0, vmax=1)
    axes[0].set_title("coherence |rho|", color=TEXT)
    wm = np.where(out[4] > 0, out[4], np.nan)[s, s]
    im1 = axes[1].imshow(wm, cmap=seq, vmin=1, vmax=7, interpolation="nearest")
    axes[1].set_title("adaptive strip width (white: Omega)", color=TEXT)
    im2 = axes[2].imshow(out[0][s, s], cmap="twilight", vmin=-np.pi, vmax=np.pi)
    axes[2].set_title("filtered phase, adaptive 9x9", color=TEXT)
    for ax, im, lab in zip(axes, (im0, im1, im2), ("|rho|", "w", "rad")):
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, shrink=0.8, label=lab)
    fig.savefig(OUT / "swiss_alps.png")
    plt.close(fig)
    print(f"wrote {OUT.relative_to(ROOT)}/table.png, validation.png, swiss_alps.png, numbers.json")


def main():
    p = argparse.ArgumentParser(description="adaptive strip width: calibrate / validate")
    p.add_argument("command", choices=["calibrate", "validate"])
    p.add_argument("--n", type=int, default=384, help="side of the simulated images")
    p.add_argument("--min-count", type=int, default=2000, help="pixels a cell needs to leave w = 3")
    p.add_argument("--margin", type=float, default=0.002, help="relative MSE gain needed to leave w = 3")
    p.add_argument("--repeats", type=int, default=5, help="timed runs (validate)")
    args = p.parse_args()
    calibrate(args) if args.command == "calibrate" else validate(args)


if __name__ == "__main__":
    main()
