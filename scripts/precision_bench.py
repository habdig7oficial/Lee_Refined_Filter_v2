#!/usr/bin/env python3
"""Cost against accuracy of each GPU precision on each architecture, for precision.md.

    python3 scripts/precision_bench.py [--run] [--size 2048]

--run first regenerates the measurements that this machine can reach (skipping the rest):
  * native GPU (wgpu: Metal here; WGPU_BACKEND=vulkan / dx12 elsewhere) and the CPU reference:
    `cargo run --release -p app --example precision_bench`  -> docs/precision/native_<backend>.json
  * WebGPU in Deno (wgpu over the native API, the browser package pkg/):
    `deno run binds/wasm/deno_check.js <size>`              -> docs/precision/deno_webgpu_<size>.json
Then it plots every JSON in docs/precision/ into docs/precision/cost_vs_error.png: end-to-end
time (phase only) against the median |dpsi| from the f64 CPU filter, one point per
(architecture, precision), at one image size.
"""
import glob
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "precision")
PRECISIONS = ["f32", "df64-sums", "df64"]
MARKERS = {"f32": "o", "df64-sums": "s", "df64": "D"}


def run(size):
    os.makedirs(OUT, exist_ok=True)
    backend = os.environ.get("WGPU_BACKEND", "metal" if sys.platform == "darwin" else "native")
    with open(os.path.join(OUT, f"native_{backend}.json"), "w") as f:
        subprocess.run(["cargo", "run", "--release", "-p", "app", "--example", "precision_bench", "--", "512", str(size)], cwd=ROOT, stdout=f, check=True)
    if shutil.which("deno"):
        subprocess.run(["deno", "run", "--allow-read", "--allow-write", "deno_check.js", str(size), os.path.join(OUT, f"deno_webgpu_{size}.json")],
                       cwd=os.path.join(ROOT, "binds", "wasm"), check=True)
    else:
        print("deno not found: WebGPU (Deno) skipped")


def points(size):
    """[(architecture, precision, ms, median)] and {architecture: cpu ms}."""
    pts, cpu = [], {}
    for path in sorted(glob.glob(os.path.join(OUT, "*.json"))):
        d = json.load(open(path))
        if "runs" in d:  # native precision_bench
            arch = f"native {d['backend']} ({d['adapter']})"
            for r in d["runs"]:
                if r["size"] != size:
                    continue
                if r["precision"] == "cpu-f64":
                    cpu["native CPU, rayon"] = r["phase_ms"]
                else:
                    pts.append((arch, r["precision"], r["phase_ms"], r["median"]))
        elif "rows" in d:  # deno_check.js
            arch = f"WebGPU, {d['runtime']} ({d['adapter']})"
            for r in d["rows"]:
                if r["size"] != size or r["config"] != "phase only":
                    continue
                if r["device"] == "wasm-cpu":
                    cpu["wasm CPU, 1 thread"] = r["ms"]
                else:
                    pts.append((arch, r["precision"], r["ms"], r["median"]))
    return pts, cpu


def plot(size):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts, cpu = points(size)
    if not pts:
        sys.exit(f"no measurements at {size} in {OUT}")
    archs = sorted(dict.fromkeys(a for a, *_ in pts), key=lambda a: (not a.startswith("native"), a))
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # categorical slots, fixed order
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for s in ax.spines.values():
        s.set_color("#999999")
    ax.grid(True, which="major", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for i, a in enumerate(archs):
        mine = sorted((p for p in pts if p[0] == a), key=lambda p: PRECISIONS.index(p[1]))
        ax.plot([p[2] for p in mine], [p[3] for p in mine], color=colors[i], linewidth=2, alpha=0.5, zorder=1)
        for _, prec, ms, med in mine:
            ax.scatter(ms, med, s=64, marker=MARKERS[prec], color=colors[i], edgecolor="white", linewidth=2, zorder=2)
            # alternate architectures label below / above their points, so close f32 points do not collide
            ax.annotate(f"{prec}  {ms:.0f} ms", (ms, med), xytext=(8, -12 if i % 2 == 0 else 6), textcoords="offset points", fontsize=8, color="#191919")
    for name, ms in cpu.items():
        ax.axvline(ms, color="#666666", linewidth=1, linestyle=(0, (4, 3)), zorder=0)
        ax.annotate(f"{name}\n{ms:.0f} ms (the f64 reference)", (ms, 1e-12), xytext=(-6, 0), textcoords="offset points", ha="right", fontsize=7.5, color="#666666")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(f"end-to-end time, {size}×{size}, phase only (ms, log)", color="#191919")
    ax.set_ylabel("median |Δψ̂| against the f64 CPU (rad, log)", color="#191919")
    ax.tick_params(colors="#666666", labelsize=8)
    handles = [plt.Line2D([], [], color=colors[i], linewidth=2, label=a) for i, a in enumerate(archs)]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(0.02, 0.5))
    ax.set_title("Cost and accuracy of each GPU precision", fontsize=11, color="#191919", loc="left")
    fig.tight_layout()
    path = os.path.join(OUT, "cost_vs_error.png")
    fig.savefig(path)
    print(path)


if __name__ == "__main__":
    args = sys.argv[1:]
    size = int(args[args.index("--size") + 1]) if "--size" in args else 2048
    if "--run" in args:
        run(size)
    plot(size)
