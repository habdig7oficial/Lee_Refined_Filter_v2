#!/usr/bin/env python3
r"""Extract the Lee et al. (2020) windows from the paper's figures.

Run once from the repository root (needs `pdftoppm` from poppler, OpenCV and NumPy):

    binds/python/.env/bin/python scripts/lee2020_masks.py

Sources (``LeePapers/Lee2020.pdf``, all three figures are vector graphics):

* Fig. 1, page 2: the 4 preprocessing windows, 9x9 grids, angles 3pi/32, 11pi/32, 19pi/32, 27pi/32;
* Fig. 2, page 3: the 20 directional windows, 11x11 grids, angles q*pi/20 (row-major);
* Fig. 3, page 3: the omnidirectional window, a 5x5 block drawn in a 9x9 grid.

Method: render at 600 dpi, binarise, take every large square connected component as one grid,
split its bounding box into n x n equal cells and threshold the mean darkness of the central 30 %
of each cell. Two self-checks guard the reading: every cell must be far from the threshold
(margin reported), and the grid lines predicted by the equal split must be dark between adjacent
white cells.

Coordinates: the figures draw y upwards (pi/4 rises to the right). The library, like vieira's
strips, uses (dx, dy) with dy = row offset, i.e. y downwards; the script stores dy = row - centre
and checks the convention by maximising the Jaccard overlap with vieira's 11x11 strips (w = 3).

Outputs:

* ``lib/src/model/lee/masks.rs``: generated const point lists;
* ``docs/lee2020/extracted_fig{1,2,3}.png``: original crop | extracted cells, for visual checking;
* ``docs/lee2020/r_transcription_diff.md``: every cell where the R transcription
  (``../Lee_Refined_Filter/src/tests/magic_points/magic_points_test.R``) differs from Fig. 2.
"""

from __future__ import annotations

import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PDF = ROOT / "LeePapers" / "Lee2020.pdf"
R_FILE = ROOT.parent / "Lee_Refined_Filter" / "src" / "tests" / "magic_points" / "magic_points_test.R"
OUT_RS = ROOT / "lib" / "src" / "model" / "lee" / "masks.rs"
OUT_DOCS = ROOT / "docs" / "lee2020"
DPI = 600


def render(page: int, tmp: Path) -> np.ndarray:
    stem = tmp / f"p{page}"
    subprocess.run(["pdftoppm", "-f", str(page), "-l", str(page), "-r", str(DPI), "-gray", "-png",
                    str(PDF), str(stem)], check=True)
    (png,) = tmp.glob(f"p{page}*.png")
    return cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)


def find_grids(gray: np.ndarray, close: int = 1, min_side: int = 200, max_side: int = 700):
    """Bounding boxes (x, y, w, h) of square connected components in the size range."""
    dark = (gray < 128).astype(np.uint8)
    # Fig. 1's white separators cut through the frame: close small gaps first (Fig. 2's grids
    # are only ~11 px apart, so page 3 is not closed).
    if close > 1:
        dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    boxes = []
    for x, y, w, h, area in stats[1:n]:
        if min_side <= w <= max_side and min_side <= h <= max_side and abs(w - h) <= 0.12 * w:
            boxes.append((int(x), int(y), int(w), int(h)))
    return boxes


def read_grid(gray: np.ndarray, box, n: int):
    """Cells of an n x n grid: (mask[row, col], darkness margin, grid-line check fraction)."""
    x, y, w, h = box
    cw, ch = w / n, h / n
    dark = 1.0 - gray[y:y + h, x:x + w].astype(float) / 255.0
    mean = np.zeros((n, n))
    for r in range(n):
        for c in range(n):
            y0, y1 = int((r + 0.35) * ch), int((r + 0.65) * ch)
            x0, x1 = int((c + 0.35) * cw), int((c + 0.65) * cw)
            mean[r, c] = dark[y0:y1, x0:x1].mean()
    mask = mean > 0.5
    margin = float(np.abs(mean - 0.5).min())
    # Predicted grid lines between two white cells must be dark.
    hits = total = 0
    for r in range(n):
        for c in range(n - 1):
            if not mask[r, c] and not mask[r, c + 1]:
                xl, yl = int((c + 1) * cw), int((r + 0.5) * ch)
                total += 1
                hits += dark[yl, max(xl - 3, 0):xl + 4].max() > 0.5
    return mask, margin, hits / max(total, 1)


def to_points(mask: np.ndarray):
    """(dx, dy) offsets, dy = row offset (downwards), row-major."""
    e = mask.shape[0] // 2
    return [(c - e, r - e) for r in range(mask.shape[0]) for c in range(mask.shape[1]) if mask[r, c]]


def rows_then_x(boxes, tol):
    boxes = sorted(boxes, key=lambda b: b[1])
    rows, cur = [], [boxes[0]]
    for b in boxes[1:]:
        if abs(b[1] - cur[0][1]) <= tol:
            cur.append(b)
        else:
            rows.append(cur)
            cur = [b]
    rows.append(cur)
    return [b for row in rows for b in sorted(row, key=lambda b: b[0])]


def vieira_strip(q: int, n: int = 11, m: int = 20, w: float = 3.0, flip: bool = False):
    t = q * math.pi / m
    e = n // 2
    out = set()
    for y in range(-e, e + 1):
        for x in range(-e, e + 1):
            yy = -y if flip else y
            if abs(x * math.sin(t) - yy * math.cos(t)) <= w / 2 + 1e-9:
                out.add((x, y))
    return out


def jaccard(a, b):
    return len(a & b) / len(a | b)


def parse_r(path: Path, n: int = 11):
    """windowK[rows, cols] <- TRUE (1-based, K = 1..20) -> list of masks, window K -> Fig. 2 q = K - 1."""
    pat = re.compile(r"^\s*window(\d+)\[\s*([\d:]+)\s*,\s*([\d:]+)\s*\]\s*<-\s*TRUE")
    rng = lambda s: range(int(s.split(":")[0]), int(s.split(":")[-1]) + 1)
    masks = {}
    for line in path.read_text().splitlines():
        mt = pat.match(line)
        if mt:
            k = int(mt.group(1))
            mk = masks.setdefault(k, np.zeros((n, n), bool))
            for r in rng(mt.group(2)):
                for c in rng(mt.group(3)):
                    mk[r - 1, c - 1] = True
    return [masks[k] for k in sorted(masks)]


def draw_panel(gray, boxes, masks, labels, path: Path, scale=0.5):
    """Original crop on top, extracted cells (black) below, same layout."""
    x0 = min(b[0] for b in boxes) - 20
    y0 = min(b[1] for b in boxes) - 20
    x1 = max(b[0] + b[2] for b in boxes) + 20
    y1 = max(b[1] + b[3] for b in boxes) + 110  # keep the printed labels
    crop = cv2.cvtColor(gray[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)
    synth = np.full_like(crop, 255)
    for (x, y, w, h), mk, lab in zip(boxes, masks, labels):
        n = mk.shape[0]
        for r in range(n):
            for c in range(n):
                p0 = (int(x - x0 + c * w / n), int(y - y0 + r * h / n))
                p1 = (int(x - x0 + (c + 1) * w / n), int(y - y0 + (r + 1) * h / n))
                cv2.rectangle(synth, p0, p1, (0, 0, 0) if mk[r, c] else (255, 255, 255), -1)
                cv2.rectangle(synth, p0, p1, (160, 160, 160), 1)
        # centre cell outlined in red: the origin of the point lists
        e = n // 2
        cv2.rectangle(synth, (int(x - x0 + e * w / n), int(y - y0 + e * h / n)),
                      (int(x - x0 + (e + 1) * w / n), int(y - y0 + (e + 1) * h / n)), (0, 0, 255), 3)
        cv2.putText(synth, lab, (x - x0, y - y0 + h + 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
    gap = np.full((30, crop.shape[1], 3), 255, np.uint8)
    out = np.vstack([crop, gap, synth])
    out = cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), out)


def rs_list(points, indent="    "):
    """`&[...]` with 8 points per line, so the generated file stays readable."""
    items = [f"({dx}, {dy})" for dx, dy in points]
    rows = [", ".join(items[i:i + 8]) for i in range(0, len(items), 8)]
    inner = f",\n{indent}    ".join(rows)
    return f"&[\n{indent}    {inner},\n{indent}]"


def main() -> int:
    OUT_DOCS.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        p2, p3 = render(2, tmp), render(3, tmp)

    # ---- Fig. 1: 4 grids on page 2 ----
    b1 = rows_then_x(find_grids(p2, close=9), tol=50)
    assert len(b1) == 4, f"Fig. 1: expected 4 grids, found {len(b1)}: {b1}"
    # ---- Figs. 2 and 3 on page 3: 20 equal grids + 1 larger ----
    b3 = find_grids(p3)
    side = np.median([b[2] for b in b3])
    b2 = rows_then_x([b for b in b3 if abs(b[2] - side) <= 0.05 * side], tol=50)
    bo = [b for b in b3 if abs(b[2] - side) > 0.05 * side]
    assert len(b2) == 20, f"Fig. 2: expected 20 grids, found {len(b2)}"
    assert len(bo) == 1, f"Fig. 3: expected 1 grid, found {len(bo)}: {bo}"

    report = []
    def read_all(gray, boxes, n, name):
        out = []
        for i, b in enumerate(boxes):
            mk, margin, lines = read_grid(gray, b, n)
            report.append(f"{name}[{i}]: {mk.sum():3d} cells, margin {margin:.2f}, grid lines {lines:.3f}")
            assert margin > 0.2, f"{name}[{i}]: ambiguous cell (margin {margin:.2f})"
            assert lines > 0.95, f"{name}[{i}]: grid split does not match the drawn lines ({lines:.3f})"
            out.append(mk)
        return out

    pre = read_all(p2, b1, 9, "fig1")
    dirs = read_all(p3, b2, 11, "fig2")
    (omni,) = read_all(p3, bo, 9, "fig3")
    print("\n".join(report))

    # Omni: must be the centred 5x5 block.
    expect = np.zeros((9, 9), bool)
    expect[2:7, 2:7] = True
    assert (omni == expect).all(), "Fig. 3 is not the centred 5x5 block"
    centre_missing = [f"fig1[{i}]" for i, m in enumerate(pre) if not m[4, 4]] + \
                     [f"fig2[{q}]" for q, m in enumerate(dirs) if not m[5, 5]]
    print("windows without the centre:", centre_missing or "none")

    # ---- Orientation against vieira ----
    pts = [set(to_points(m)) for m in dirs]
    j_as = np.mean([jaccard(p, vieira_strip(q)) for q, p in enumerate(pts)])
    j_fl = np.mean([jaccard(p, vieira_strip(q, flip=True)) for q, p in enumerate(pts)])
    print(f"mean Jaccard with vieira: dy downwards {j_as:.3f}, dy flipped {j_fl:.3f}")
    # Both store (dx, dy = row offset); vieira's theta is measured in (x, row) coordinates
    # (clockwise on screen), Lee's figure counter-clockwise (y up), so Lee q matches the
    # y-flipped vieira strip q, i.e. vieira window (m - q) mod m.
    flipped = j_fl > j_as
    jac = [jaccard(p, vieira_strip(q, flip=True)) for q, p in enumerate(pts)]

    # ---- Symmetry of the hand-drawn masks: q <-> point reflection, and q <-> m - q mirror ----
    sym_c = [q for q, m in enumerate(dirs) if not (m == m[::-1, ::-1]).all()]
    sym_m = [q for q in range(1, 20) if not (dirs[q] == dirs[20 - q][:, ::-1]).all()]
    print("not centrally symmetric:", sym_c)
    print("q vs 20-q not mirror images (differing cells):",
          {q: int((dirs[q] != dirs[20 - q][:, ::-1]).sum()) for q in sym_m if q < 10})

    # ---- Diff against the R transcription ----
    diff = ["# Lee 2020 Fig. 2 vs. the R transcription", "",
            "Generated by `scripts/lee2020_masks.py`. R window $K$ is Fig. 2 window $q = K - 1$",
            "($\\theta = q\\pi/20$). Cells are given as R's 1-based `[row, col]`.", "",
            "| $q$ | in Fig. 2 only | in R only |", "|---|---|---|"]
    ndiff = 0
    if R_FILE.exists():
        rmasks = parse_r(R_FILE)
        assert len(rmasks) == 20, f"R: expected 20 windows, found {len(rmasks)}"
        for q, (f, r) in enumerate(zip(dirs, rmasks)):
            fo = [f"[{a + 1},{b + 1}]" for a, b in zip(*np.nonzero(f & ~r))]
            ro = [f"[{a + 1},{b + 1}]" for a, b in zip(*np.nonzero(r & ~f))]
            if fo or ro:
                ndiff += 1
                diff.append(f"| {q} | {' '.join(fo) or '—'} | {' '.join(ro) or '—'} |")
        diff += ["", f"{ndiff} of 20 windows differ."]
    else:
        diff += ["", f"R file not found at `{R_FILE}`; no diff."]
    (OUT_DOCS / "r_transcription_diff.md").write_text("\n".join(diff) + "\n")
    print(f"R transcription: {ndiff} of 20 windows differ (docs/lee2020/r_transcription_diff.md)")

    # ---- Figures ----
    draw_panel(p2, b1, pre, ["3pi/32", "11pi/32", "19pi/32", "27pi/32"], OUT_DOCS / "extracted_fig1.png")
    draw_panel(p3, b2, dirs, [f"{q}pi/20" for q in range(20)], OUT_DOCS / "extracted_fig2.png", scale=0.4)
    draw_panel(p3, bo, [omni], ["omni"], OUT_DOCS / "extracted_fig3.png")

    # ---- Rust ----
    pre_pts = [to_points(m) for m in pre]
    dir_pts = [to_points(m) for m in dirs]
    lines = [
        "//! Lee et al. (2020) windows, **generated** by `scripts/lee2020_masks.py` from the paper's",
        "//! Figs. 1–3 (`LeePapers/Lee2020.pdf`, rendered at 600 dpi). Do not edit by hand; rerun the",
        "//! script (it is deterministic, regenerating gives no diff).",
        "//!",
        "//! Points are offsets $(\\Delta x, \\Delta y)$ from the centre pixel, $\\Delta y$ = row offset",
        "//! (downwards), row-major, exactly as drawn. The paper's angles are counter-clockwise on",
        "//! screen ($y$ up), vieira's are measured in $(x, \\text{row})$ coordinates (clockwise on",
        "//! screen), so Lee window $q$ has the direction of vieira window $(m - q) \\bmod m$",
        f"//! (mean Jaccard overlap of those pairs, vieira $11 \\times 11$, $w = 3$: {np.mean(jac):.3f}).",
        "//!",
        "//! * [`PRE`]: Fig. 1, $9 \\times 9$ grids, $\\gamma\\_s = \\frac{3\\pi}{32} + s\\frac{\\pi}{4}$;",
        "//! * [`DIRECTIONAL`]: Fig. 2, $11 \\times 11$ grids, $\\theta\\_q = \\frac{q\\pi}{20}$;",
        "//! * [`OMNI`]: Fig. 3, the centred $5 \\times 5$ block (drawn in a $9 \\times 9$ grid).",
        "",
        "/// One window as a list of $(\\Delta x, \\Delta y)$ offsets.",
        "pub type Points = &'static [(i8, i8)];",
        "",
        "/// Side of the directional windows (Fig. 2).",
        "pub const SIDE: usize = 11;",
        "/// Side of the preprocessing windows (Fig. 1).",
        "pub const PRE_SIDE: usize = 9;",
        "/// Number of directional windows $m$.",
        "pub const NUM_WINDOWS: usize = 20;",
        "/// Number of preprocessing windows.",
        "pub const NUM_PRE: usize = 4;",
        "",
        "/// Fig. 1: the 4 preprocessing windows, $s = 0..4$.",
        "pub const PRE: [Points; NUM_PRE] = [",
        *[f"    // s = {s}, {3 + 8 * s}pi/32, {len(p)} points\n    {rs_list(p)}," for s, p in enumerate(pre_pts)],
        "];",
        "",
        "/// Fig. 2: the 20 directional windows, $q = 0..20$.",
        "pub const DIRECTIONAL: [Points; NUM_WINDOWS] = [",
        *[f"    // q = {q}, {q}pi/20, {len(p)} points\n    {rs_list(p)}," for q, p in enumerate(dir_pts)],
        "];",
        "",
        "/// Fig. 3: the omnidirectional window, $[-2, 2]^2$.",
        f"pub const OMNI: Points = {rs_list(to_points(omni), indent='')};",
        "",
    ]
    if not flipped:
        sys.exit("unexpected: Fig. 2 matches vieira without mirroring; update the docs above")
    OUT_RS.write_text("\n".join(lines))
    print(f"wrote {OUT_RS.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
