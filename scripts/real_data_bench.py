"""GPU benchmark of the full filter on real interferograms.

``prep`` exports an interferogram once as raw little-endian files for the Rust benchmark
(``app/examples/real_data.rs``), under ``target/real_data/<name>``:

* ``<name>.c64``: the complex interferogram $z$, row-major ``complex64``;
* ``<name>.coh.f32``: the coherence raster $\\vert\\rho\\vert$ (``float32``), if there is one;
* ``<name>.json``: ``rows``, ``cols``, ``looks`` and where the data came from.

Invalid samples (NaN, outside the swath) become $z = 0$ and $\\vert\\rho\\vert = 0$, as in
``compare_swiss_alps.py``.

Sources:

* ``swiss``: the NISAR RIFG ``inputs/swiss_alps.h5`` (wrapped interferogram + coherence, $L = 30$);
* ``tif``: a wrapped-phase GeoTIFF (radians) and optionally a coherence GeoTIFF, e.g. a
  COMET-LiCSAR ``*.geo.diff_pha.tif`` / ``*.geo.cc.tif`` pair (coherence stored as 0-255 is
  rescaled to [0, 1]; coherence 0 marks samples outside the swath); $z = e^{j\\psi}$ (the phase
  is all the filter uses).

``python`` times ``filter.lee2020_filter(device="gpu")`` from Python on the exported data (the
path a Python user takes, including NumPy conversions).

Usage:
    python scripts/real_data_bench.py prep swiss
    python scripts/real_data_bench.py prep tif --phase X.diff_pha.tif [--coh X.cc.tif] --name s1 --looks 20
    cargo run --release -p app --example real_data -- target/real_data/swiss_alps
    python scripts/real_data_bench.py python target/real_data/swiss_alps
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "target" / "real_data"
SWISS = ROOT / "inputs" / "swiss_alps.h5"
GROUP = "science/LSAR/RIFG/swaths/frequencyA/interferogram/HH"


def save(name, z, coh, looks, source):
    OUT.mkdir(parents=True, exist_ok=True)
    bad = ~np.isfinite(z)
    z = np.where(bad, 0, z).astype("<c8")
    z.tofile(OUT / f"{name}.c64")
    meta = {"rows": int(z.shape[0]), "cols": int(z.shape[1]), "looks": looks, "source": source,
            "invalid_samples": int(bad.sum()), "coherence": coh is not None}
    if coh is not None:
        coh = np.where(np.isfinite(coh), coh, 0).astype("<f4")
        coh.tofile(OUT / f"{name}.coh.f32")
        meta["coherence_mean"] = float(coh[~bad].mean()) if (~bad).any() else 0.0
    (OUT / f"{name}.json").write_text(json.dumps(meta, indent=1))
    print(f"{OUT / name}: {z.shape[0]} x {z.shape[1]}, {meta['invalid_samples']} invalid samples")


def prep(args):
    if args.source == "swiss":
        import h5py
        with h5py.File(SWISS) as f:
            g = f[GROUP]
            z = g["wrappedInterferogram"][...]
            coh = g["coherenceMagnitude"][...]
        save(args.name or "swiss_alps", z, coh, args.looks or 30.0, str(SWISS.relative_to(ROOT)) + ":" + GROUP)
    else:
        import rasterio
        with rasterio.open(args.phase) as r:
            psi = r.read(1).astype(np.float64)
            nodata = r.nodata
        if nodata is not None:
            psi[psi == nodata] = np.nan
        z = np.exp(1j * psi).astype(np.complex64)
        coh = None
        if args.coh:
            with rasterio.open(args.coh) as r:
                coh = r.read(1).astype(np.float64)
                cnd = r.nodata
            if cnd is not None:
                coh[coh == cnd] = np.nan
            if np.nanmax(coh) > 1.0:  # LiCSAR stores coherence as 0-255
                coh = coh / 255.0
            coh[~np.isfinite(psi)] = np.nan
            # LiCSAR has no nodata tag: outside the swath phase and coherence are both 0
            psi[coh == 0] = np.nan
            z = np.exp(1j * psi).astype(np.complex64)
        if args.looks is None:
            raise SystemExit("--looks is required for GeoTIFF input (the product's number of looks)")
        save(args.name or Path(args.phase).stem, z, coh, args.looks, str(args.phase))


def python_bench(args):
    import warnings
    import insar_phase_filter as filter
    meta = json.loads(Path(args.prefix + ".json").read_text())
    rows, cols = meta["rows"], meta["cols"]
    z = np.fromfile(args.prefix + ".c64", dtype="<c8").reshape(rows, cols)
    coh = np.fromfile(args.prefix + ".coh.f32", dtype="<f4").reshape(rows, cols).astype(np.float64) if meta["coherence"] else None
    noise = filter.NoiseStats(meta["looks"])
    filter.lee2020_filter(np.ascontiguousarray(z[:64, :64]), noise, device="gpu")  # warm-up: device, pipelines
    for label, c in [("coherence raster", coh), ("local coherence", None)]:
        if label == "coherence raster" and coh is None:
            continue
        best = np.inf
        for _ in range(args.repeat):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                t = time.perf_counter()
                filter.lee2020_filter(z, noise, coherence=c, device="gpu")
                best = min(best, time.perf_counter() - t)
            if any(issubclass(x.category, RuntimeWarning) for x in w):
                raise SystemExit("the GPU was not used (fell back to the CPU)")
        print(f"python gpu, {label:17} {rows} x {cols}: {1e3 * best:8.1f} ms  ({rows * cols / best / 1e6:6.0f} Mpx/s, best of {args.repeat})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prep")
    a.add_argument("source", choices=["swiss", "tif"])
    a.add_argument("--phase", help="wrapped phase GeoTIFF (radians)")
    a.add_argument("--coh", help="coherence GeoTIFF (0-1 or 0-255)")
    a.add_argument("--name")
    a.add_argument("--looks", type=float)
    b = sub.add_parser("python")
    b.add_argument("prefix")
    b.add_argument("--repeat", type=int, default=3)
    args = p.parse_args()
    prep(args) if args.cmd == "prep" else python_bench(args)


if __name__ == "__main__":
    main()
