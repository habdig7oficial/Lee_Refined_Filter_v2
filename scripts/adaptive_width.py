#!/usr/bin/env python3
r"""Calibrate and validate the adaptive MMSE strip width (``lib::model::vieira::adaptive``).

The filter picks, per pixel, the width :math:`w` of vieira's strip
:math:`|x\sin\theta - y\cos\theta| \le w/2` that the MMSE stage averages over, from a table
indexed by the noise limit :math:`\psi_\xi(|\rho|, L)` and the local fringe rate :math:`\hat k`
(``filter.fringe_rate``). The window selection keeps the :math:`w = 3` strips.

``collect``:
    Simulates interferograms with known phase (surfaces and noise model of ``lee2020_validate.py``)
    for the *training* and the held-out *validation* specs, runs the filter with every fixed width
    (``width=w``), with the true coherence raster and with the local estimate, and stores per case
    the summed squared error of the filtered phase per :math:`(\psi_\xi, \hat k)` cell and width
    (plus the :math:`\Omega` pixels, which no width changes) and the number of pixels per cell. Because an adaptive pixel *is* the
    fixed-width result of the width its cell picks (Rust test
    ``adaptive_is_the_picked_fixed_width_per_pixel``), any table can then be scored exactly
    from these sums. Writes ``docs/adaptive_width/sums_{train,valid}.npz``.

``calibrate``:
    Fits the table on the training sums: each case is normalised by its own w = 3 error (so
    low-noise cases weigh as much as noisy ones), both coherence sources pooled; a cell leaves
    w = 3 for the best width in 1.5 ... 6.0 if that lowers its error by more than ``--margin`` and
    it holds at least ``--min-count`` training pixels (rarely reached cells are not fitted to noise).
    Writes ``lib/src/model/vieira/strip_table.rs``; rebuild the module afterwards.

``validate`` (needs the rebuilt module):
    Scores the table on the held-out sums (adaptive vs. w = 3 vs. the best fixed width per case),
    checks the rebuilt module against that score on a few cases, then the ``swiss_alps`` crop
    (residues, pseudo-coherence, width map) and run times. Writes ``docs/adaptive_width/``.

Usage (repo root, ``binds/python/.env`` active)::

    python scripts/adaptive_width.py collect          # ~10 min on the GPU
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

import insar_phase_filter as filter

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
WIDTHS = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0]  # filter.MaskList.supported_widths(9)
I3 = WIDTHS.index(3.0)
ALLOWED = [WIDTHS.index(w) for w in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0)]
NCELL = (len(PSI_EDGES) + 1) * (len(K_EDGES) + 1)


def collect(args):
    assert filter.MaskList.supported_widths(9) == WIDTHS
    OUT.mkdir(parents=True, exist_ok=True)
    for name, spec in (("train", TRAIN), ("valid", VALID)):
        sums, meta, t0 = [], [], time.time()
        for m, phi, z in cases(spec, args.n):
            noise = filter.NoiseStats(float(m["looks"]))
            for size in SIZES:
                e = size // 2
                pc, k = phi[e:-e, e:-e], filter.fringe_rate(z, size)
                for mode, coh in (("raster", np.full(phi.shape, m["rho"])), ("local", None)):
                    base = filter.lee2020_filter(z, noise, coherence=coh, size=size, width=3.0, device=args.device, with_width=True)
                    used = base[4] > 0
                    cell = cell_of(noise.psi_xi(base[2].ravel()).reshape(k.shape), k)[used]
                    s = np.zeros((len(WIDTHS) + 1, NCELL + 1))  # last row: pixels per cell
                    s[-1, :NCELL] = np.bincount(cell, minlength=NCELL)
                    s[-1, NCELL] = (~used).sum()
                    for wi, w in enumerate(WIDTHS):
                        est = base[0] if w == 3.0 else filter.lee2020_filter(z, noise, coherence=coh, size=size, width=w, device=args.device)[0]
                        err = wrap(est - pc) ** 2
                        s[wi, :NCELL] = np.bincount(cell, weights=err[used], minlength=NCELL)
                        s[wi, NCELL] = err[~used].sum()
                    sums.append(s)
                    meta.append({**m, "size": size, "coherence": mode, "pixels": int(err.size)})
            print(f"  {name} {m}  {time.time() - t0:.0f} s", flush=True)
        np.savez_compressed(OUT / f"sums_{name}.npz", sums=np.array(sums), meta=json.dumps(meta))


def load_sums(name):
    """Error sums ``[case, width, cell]`` (the last cell: Omega pixels) and pixel counts ``[case, cell]``."""
    d = np.load(OUT / f"sums_{name}.npz")
    s = d["sums"]
    return s[:, :-1], s[:, -1], json.loads(str(d["meta"]))


def fit(sums, counts, meta, size, margin, min_count):
    sel = [i for i, m in enumerate(meta) if m["size"] == size]
    t = sum(sums[i] / sums[i][I3].sum() for i in sel)
    n = counts[sel].sum(0)
    tab = np.full(NCELL, I3)
    for c in range(NCELL):
        if n[c] < min_count:  # too few training pixels: keep the default
            continue
        b = ALLOWED[int(np.argmin(t[ALLOWED, c]))]
        if t[I3, c] - t[b, c] > margin * t[I3, c]:
            tab[c] = b
    return tab


def score(sums, meta, tab):
    """Per case: RMS of adaptive / w = 3 and of the best fixed width / w = 3 (exact, see collect)."""
    out = []
    for s, m in zip(sums, meta):
        e3 = s[I3].sum()
        ea = s[tab, np.arange(NCELL)].sum() + s[I3, NCELL]
        out.append({**m, "adaptive": float(np.sqrt(ea / e3)), "oracle": float(np.sqrt(s.sum(1).min() / e3)),
                    "oracle_width": WIDTHS[int(np.argmin(s.sum(1)))], "w3_rms_deg": float(np.degrees(np.sqrt(e3 / m["pixels"])))})
    return out


def summarise(rows):
    res = {}
    for size in SIZES:
        for mode in ("raster", "local"):
            r = [x for x in rows if x["size"] == size and x["coherence"] == mode]
            a, o = np.array([x["adaptive"] for x in r]), np.array([x["oracle"] for x in r])
            res[f"{size}x{size} {mode}"] = {"cases": len(r), "mean": float(a.mean()), "worst": float(a.max()), "best": float(a.min()),
                                            "share_better": float((a < 1).mean()), "share_worse_1pct": float((a > 1.01).mean()),
                                            "oracle_mean": float(o.mean())}
    return res


def calibrate(args):
    sums, counts, meta = load_sums("train")
    tables = {s: fit(sums, counts, meta, s, args.margin, args.min_count) for s in SIZES}
    for s in SIZES:
        n = counts[[m["size"] == s for m in meta]].sum(0)[:NCELL]
        print(f"{s}x{s}: {(n < args.min_count).sum()} of {NCELL} cells under {args.min_count} training pixels (kept at w = 3)")
    train = summarise([r for s in SIZES for r in score(sums[[m["size"] == s for m in meta]], [m for m in meta if m["size"] == s], tables[s])])
    for k, v in train.items():
        print(f"training {k:16} adaptive / w=3: mean {v['mean']:.4f}  worst {v['worst']:.4f}")
    nk = len(K_EDGES) + 1
    for s in SIZES:
        print(f"{s}x{s}: rows psi_xi bins (low noise first), columns k-hat bins (slow first)")
        for bp in range(len(PSI_EDGES) + 1):
            print("   " + " ".join(f"{WIDTHS[tables[s][bp * nk + bk]]:4.1f}" for bk in range(nk)))
    fmt = lambda v: ", ".join(str(x) for x in v)
    TABLE_RS.write_text(
        "//! Generated by `scripts/adaptive_width.py calibrate`; do not edit by hand.\n"
        f"//! Training: {json.dumps(TRAIN)}, {args.n}^2 pixels per image, coherence raster and local\n"
        f"//! estimate pooled, each case normalised by its w = 3 error, widths 1.5 ... 6.0, margin {args.margin},\n"
        f"//! cells with fewer than {args.min_count} training pixels kept at w = 3.\n"
        f"//! Training RMS ratio adaptive / w = 3 (mean): "
        + ", ".join(f"{k} {v['mean']:.4f}" for k, v in train.items()) + ".\n"
        "//! Rows: psi_xi bins (low noise first); columns: k-hat bins; values: index into STRIP_WIDTHS.\n\n"
        "/// Bin edges of $\\psi\\_\\xi$ (rad).\n"
        f"pub const PSI_EDGES: [f64; {len(PSI_EDGES)}] = [{fmt(PSI_EDGES)}];\n"
        "/// Bin edges of $\\hat k$ (rad/px).\n"
        f"pub const K_EDGES: [f64; {len(K_EDGES)}] = [{fmt(K_EDGES)}];\n"
        + "".join(
            f"/// Candidate index per cell, ${s} \\times {s}$ windows.\n"
            f"#[rustfmt::skip]\npub const TABLE{s}: [u8; {NCELL}] = [\n"
            + "".join("    " + ", ".join(f"{v:2d}" for v in tables[s][r * nk:(r + 1) * nk]) + ",\n" for r in range(len(PSI_EDGES) + 1))
            + "];\n" for s in SIZES))
    json.dump({"train": TRAIN, "n": args.n, "margin": args.margin, "min_count": args.min_count, "psi_edges": PSI_EDGES, "k_edges": K_EDGES, "widths": WIDTHS,
               "allowed": [WIDTHS[i] for i in ALLOWED], "tables": {s: tables[s].tolist() for s in SIZES}, "training": train},
              open(OUT / "calibration.json", "w"), indent=1)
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
    widths = WIDTHS
    cal = json.load(open(OUT / "calibration.json"))
    sums, _, meta = load_sums("valid")
    rows = []
    for size in SIZES:
        sel = [i for i, m in enumerate(meta) if m["size"] == size]
        rows += score(sums[sel], [meta[i] for i in sel], np.array(cal["tables"][str(size)]))
    summary = summarise(rows)
    print("\nRMS error relative to fixed w = 3, held-out validation (< 1 is better):")
    for k, v in summary.items():
        print(f"  {k:16} adaptive mean {v['mean']:.4f} (best {v['best']:.3f}, worst {v['worst']:.3f}, better in {v['share_better']:.0%}, "
              f">1% worse in {v['share_worse_1pct']:.0%})   best fixed per case {v['oracle_mean']:.4f}")
    # the rebuilt module must reproduce the table's score (it is the same rule)
    check = []
    for m, phi, z in cases({**VALID, "scales": VALID["scales"][1:2], "looks": [4], "rhos": [0.45, 0.85]}, args.n):
        noise = filter.NoiseStats(float(m["looks"]))
        for size in SIZES:
            e = size // 2
            pc = phi[e:-e, e:-e]
            ad = filter.lee2020_filter(z, noise, coherence=np.full(phi.shape, m["rho"]), size=size, device=args.device)[0]
            w3 = filter.lee2020_filter(z, noise, coherence=np.full(phi.shape, m["rho"]), size=size, width=3.0, device=args.device)[0]
            got = float(np.sqrt(np.mean(wrap(ad - pc) ** 2) / np.mean(wrap(w3 - pc) ** 2)))
            want = next(r["adaptive"] for r in rows if r["size"] == size and r["coherence"] == "raster" and r["scale"] == m["scale"]
                        and r["looks"] == m["looks"] and r["rho"] == m["rho"])
            check.append(abs(got - want))
    print(f"  module vs table score: max |difference| {max(check):.1e} (should be ~0)")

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

    json.dump({"valid": VALID, "n": args.n, "rows": rows, "summary": summary, "module_check_max_diff": max(check), "real": real},
              open(OUT / "numbers.json", "w"), indent=1)

    # ---- figures -----------------------------------------------------------------------------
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
            ax.scatter([r["oracle"] for r in sel], [r["adaptive"] for r in sel], s=14, color=color, marker=mk,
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
    p.add_argument("command", choices=["collect", "calibrate", "validate"])
    p.add_argument("--device", default="gpu", choices=["gpu", "cpu"], help="device of the filter runs")
    p.add_argument("--n", type=int, default=384, help="side of the simulated images")
    p.add_argument("--margin", type=float, default=0.01, help="relative (normalised) error gain a cell needs to leave w = 3")
    p.add_argument("--min-count", type=int, default=5000, help="training pixels (all cases pooled) a cell needs to leave w = 3")
    p.add_argument("--repeats", type=int, default=5, help="timed runs (validate)")
    args = p.parse_args()
    {"collect": collect, "calibrate": calibrate, "validate": validate}[args.command](args)


if __name__ == "__main__":
    main()
