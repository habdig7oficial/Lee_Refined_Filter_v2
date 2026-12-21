"""Filters the whole swiss_alps interferogram on the GPU and shows noisy and filtered phase.

    python binds/python/test/setup.py [--crop N] [--looks 30]

Writes two full-resolution PNGs next to this script (swiss_alps_noisy.png,
swiss_alps_filtered.png, colormap twilight over [-pi, pi]) and opens one window per image
(zoom in with the toolbar to see full resolution).
"""
import argparse
import time
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

import insar_phase_filter as filter

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
GROUP = "science/LSAR/RIFG/swaths/frequencyA/interferogram/HH"
CMAP = "twilight"

p = argparse.ArgumentParser()
p.add_argument("--crop", type=int, default=0, help="centred square crop size, 0 (default) for the whole image")
p.add_argument("--looks", type=float, default=30.0, help="number of looks L (NISAR RIFG)")
args = p.parse_args()

with h5py.File(ROOT / "inputs" / "swiss_alps.h5") as f:
    g = f[GROUP]
    rows, cols = g["wrappedInterferogram"].shape
    if args.crop:
        r0, c0 = (rows - args.crop) // 2, (cols - args.crop) // 2
        win = np.s_[r0:r0 + args.crop, c0:c0 + args.crop]
    else:
        win = np.s_[:, :]
    z = g["wrappedInterferogram"][win].astype(np.complex64)
    coh = g["coherenceMagnitude"][win].astype(np.float64)

# invalid samples (outside the swath) -> 0
z[~np.isfinite(z)] = 0
coh[~np.isfinite(coh)] = 0

noise = filter.NoiseStats(args.looks)
t = time.perf_counter()
phase, b, rho, count = filter.lee2020_filter(z, noise, coherence=coh, device="gpu", same=True)
print(f"filtered {z.shape[0]} x {z.shape[1]} in {time.perf_counter() - t:.2f} s")

for name, img, title in [
    ("noisy", np.angle(z), "noisy phase"),
    ("filtered", phase, "filtered phase (refined Lee, GPU)"),
]:
    # full-resolution file, one pixel per sample
    out = HERE / f"swiss_alps_{name}.png"
    plt.imsave(out, img, cmap=CMAP, vmin=-np.pi, vmax=np.pi)
    print(f"saved {out}")

    # one window per image
    fig, ax = plt.subplots(figsize=(10, 10 * img.shape[0] / img.shape[1]))
    fig.canvas.manager.set_window_title(title)
    im = ax.imshow(img, cmap=CMAP, vmin=-np.pi, vmax=np.pi, interpolation="nearest")
    ax.set_title(title)
    ax.set_axis_off()
    fig.colorbar(im, ax=ax, shrink=0.7, label="phase [rad]")

plt.show()
