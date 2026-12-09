import math
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon


SECTOR_SIGNS = {
    1: (1.0, 1.0),
    2: (-1.0, 1.0),
    3: (-1.0, -1.0),
    4: (1.0, -1.0),
}


def _line_intersection(
    p1: tuple[float, float],
    d1: tuple[float, float],
    p2: tuple[float, float],
    d2: tuple[float, float],
    fallback: tuple[float, float],
) -> tuple[float, float]:
    """Intersect line p1 + t*d1 with line p2 + u*d2; fallback if nearly parallel."""
    denom = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(denom) < 1e-9:
        return fallback
    diff_x = p2[0] - p1[0]
    diff_y = p2[1] - p1[1]
    t = (diff_x * d2[1] - diff_y * d2[0]) / denom
    return (p1[0] + t * d1[0], p1[1] + t * d1[1])


def _get_projected_stroke_quads(
    vertices: list[tuple[float, float]],
    thickness: float,
    max_miter_ratio: float = 4.0,
) -> list[list[tuple[float, float]]]:
    """
    Build quads for each edge that project outward and meet at mitered corner intersections,
    with a safety clamp on very sharp angles so spikes stay bounded.
    """
    if thickness <= 0 or len(vertices) < 3:
        return []

    cx = sum(v[0] for v in vertices) / len(vertices)
    cy = sum(v[1] for v in vertices) / len(vertices)
    centroid = (cx, cy)

    n = len(vertices)
    edge_dirs: list[tuple[float, float]] = []
    out_normals: list[tuple[float, float]] = []

    for i in range(n):
        a = vertices[i]
        b = vertices[(i + 1) % n]
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        length = math.hypot(dx, dy)
        if length == 0:
            edge_dirs.append((1.0, 0.0))
            out_normals.append((0.0, 1.0))
            continue

        tx, ty = dx / length, dy / length
        edge_dirs.append((tx, ty))

        cand1 = (ty, -tx)
        cand2 = (-ty, tx)
        mx = 0.5 * (a[0] + b[0])
        my = 0.5 * (a[1] + b[1])
        to_mid = (mx - centroid[0], my - centroid[1])
        nx, ny = cand1 if (cand1[0] * to_mid[0] + cand1[1] * to_mid[1]) >= 0 else cand2
        out_normals.append((nx, ny))

    # For each vertex i, find where the outward-shifted edge (i-1) meets outward-shifted edge (i)
    projected_corners: list[tuple[float, float]] = []
    max_miter_dist = thickness * max_miter_ratio

    for i in range(n):
        prev_idx = (i - 1) % n
        vertex = vertices[i]

        prev_n = out_normals[prev_idx]
        prev_d = edge_dirs[prev_idx]
        curr_n = out_normals[i]
        curr_d = edge_dirs[i]

        prev_shifted_pt = (vertex[0] + thickness * prev_n[0], vertex[1] + thickness * prev_n[1])
        curr_shifted_pt = (vertex[0] + thickness * curr_n[0], vertex[1] + thickness * curr_n[1])

        default_pt = (
            vertex[0] + thickness * 0.5 * (prev_n[0] + curr_n[0]),
            vertex[1] + thickness * 0.5 * (prev_n[1] + curr_n[1]),
        )

        inter = _line_intersection(prev_shifted_pt, prev_d, curr_shifted_pt, curr_d, default_pt)
        dist = math.hypot(inter[0] - vertex[0], inter[1] - vertex[1])
        if dist > max_miter_dist and dist > 0:
            scale = max_miter_dist / dist
            inter = (
                vertex[0] + (inter[0] - vertex[0]) * scale,
                vertex[1] + (inter[1] - vertex[1]) * scale,
            )

        projected_corners.append(inter)

    quads: list[list[tuple[float, float]]] = []
    for i in range(n):
        a = vertices[i]
        b = vertices[(i + 1) % n]
        proj_a = projected_corners[i]
        proj_b = projected_corners[(i + 1) % n]
        quads.append([a, b, proj_b, proj_a])

    return quads


def _point_in_triangle(
    px: float,
    py: float,
    v0: tuple[float, float],
    v1: tuple[float, float],
    v2: tuple[float, float],
    eps: float = 1e-9,
) -> bool:
    """Return True if point (px, py) lies inside or on triangle (v0, v1, v2)."""
    def sign(
        a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]
    ) -> float:
        return (a[0] - c[0]) * (b[1] - c[1]) - (b[0] - c[0]) * (a[1] - c[1])

    d1 = sign((px, py), v0, v1)
    d2 = sign((px, py), v1, v2)
    d3 = sign((px, py), v2, v0)

    has_neg = (d1 < -eps) or (d2 < -eps) or (d3 < -eps)
    has_pos = (d1 > eps) or (d2 > eps) or (d3 > eps)
    return not (has_neg and has_pos)


def _point_in_convex_quad(
    px: float,
    py: float,
    quad: list[tuple[float, float]],
    eps: float = 1e-9,
) -> bool:
    """Return True if (px, py) lies inside or on a 4-vertex quad."""
    if len(quad) != 4:
        return False
    return _point_in_triangle(px, py, quad[0], quad[1], quad[2], eps) or _point_in_triangle(
        px, py, quad[0], quad[2], quad[3], eps
    )


def _draw_outside_stroke(
    ax: plt.Axes,
    quads: list[list[tuple[float, float]]],
    color: str,
    alpha: float = 0.35,
    label: str | None = None,
) -> None:
    for i, quad in enumerate(quads):
        patch = Polygon(
            quad,
            closed=True,
            facecolor=color,
            edgecolor=color,
            linewidth=0.8,
            alpha=alpha,
            label=label if i == 0 else None,
        )
        ax.add_patch(patch)


def discretize_and_print_shape(
    orig_verts: list[tuple[float, float]],
    mf_verts: list[tuple[float, float]],
    orig_quads: list[list[tuple[float, float]]],
    mf_quads: list[list[tuple[float, float]]],
    grid_min_x: int,
    grid_max_x: int,
    grid_min_y: int,
    grid_max_y: int,
) -> list[tuple[int, int, str]]:
    """Discretize grid cells into discrete points and print the final shape to terminal."""
    discrete_points: list[tuple[int, int, str]] = []
    all_quads = orig_quads + mf_quads

    print("\n=== Discretized Final Shape (Legend: # = Projected Stroke, O = Original, M = Mirrored/Flipped, . = Empty) ===")
    for gy in range(grid_max_y - 1, grid_min_y - 1, -1):
        row_chars = []
        cy = gy + 0.5
        for gx in range(grid_min_x, grid_max_x):
            cx = gx + 0.5

            in_stroke = any(_point_in_convex_quad(cx, cy, q) for q in all_quads)
            in_orig = _point_in_triangle(cx, cy, orig_verts[0], orig_verts[1], orig_verts[2])
            in_mf = _point_in_triangle(cx, cy, mf_verts[0], mf_verts[1], mf_verts[2])

            if in_stroke:
                sym = "#"
            elif in_orig:
                sym = "O"
            elif in_mf:
                sym = "M"
            else:
                sym = "."

            if sym != ".":
                discrete_points.append((gx, gy, sym))
            row_chars.append(sym)

        print(f"y={gy:3d} | " + " ".join(row_chars))

    x_header = " ".join(f"{gx:1d}" if 0 <= gx <= 9 else "x" for gx in range(grid_min_x, grid_max_x))
    print("       " + "-" * len(x_header))
    print(f"x={grid_min_x}..{grid_max_x - 1} | {x_header}")
    print(f"Total discretized active cells: {len(discrete_points)}")
    return discrete_points


def solve_and_plot_sector_triangle(
    leg_x: float,
    leg_y: float,
    sector: int = 1,
    thickness: float = 0.5,
) -> tuple[float, float, float]:
    if leg_x <= 0 or leg_y <= 0:
        raise ValueError("Both legs must be positive numbers.")
    if sector not in SECTOR_SIGNS:
        raise ValueError("Sector must be 1, 2, 3, or 4.")
    if thickness < 0:
        raise ValueError("Thickness must be non-negative.")

    sx, sy = SECTOR_SIGNS[sector]

    # Calculate interior angles in degrees
    angle_origin_deg = math.degrees(math.atan2(leg_y, leg_x))
    angle_top_deg = 90.0 - angle_origin_deg
    angle_right_deg = 90.0

    # Original triangle vertices starting at (0, 0) in the selected sector
    orig_verts = [
        (0.0, 0.0),
        (sx * leg_x, 0.0),
        (sx * leg_x, sy * leg_y),
    ]
    orig_x = [v[0] for v in orig_verts] + [orig_verts[0][0]]
    orig_y = [v[1] for v in orig_verts] + [orig_verts[0][1]]

    # Mirror across x = sx * leg_x AND flip vertically across y = sy * leg_y
    mirror_x = sx * leg_x
    flip_y = sy * leg_y
    mf_verts = [(2.0 * mirror_x - x, 2.0 * flip_y - y) for (x, y) in orig_verts]
    mf_x = [v[0] for v in mf_verts] + [mf_verts[0][0]]
    mf_y = [v[1] for v in mf_verts] + [mf_verts[0][1]]

    # Full projected outward edge stroke quads
    orig_quads = _get_projected_stroke_quads(orig_verts, thickness)
    mf_quads = _get_projected_stroke_quads(mf_verts, thickness)

    # Finite grid bounds accounting for projected stroke thickness
    stroke_xs = [pt[0] for q in (orig_quads + mf_quads) for pt in q]
    stroke_ys = [pt[1] for q in (orig_quads + mf_quads) for pt in q]
    all_x = orig_x + mf_x + stroke_xs + [0.0]
    all_y = orig_y + mf_y + stroke_ys + [0.0]

    grid_min_x = math.floor(min(all_x) - 0.5)
    grid_max_x = math.ceil(max(all_x) + 0.5)
    grid_min_y = math.floor(min(all_y) - 0.5)
    grid_max_y = math.ceil(max(all_y) + 0.5)

    # Discretize and print final shape on terminal
    discrete_pts = discretize_and_print_shape(
        orig_verts,
        mf_verts,
        orig_quads,
        mf_quads,
        grid_min_x,
        grid_max_x,
        grid_min_y,
        grid_max_y,
    )

    fig, ax = plt.subplots(figsize=(8, 8))

    # Original triangle + projected outside edge stroke
    ax.plot(orig_x, orig_y, color="#1f77b4", linewidth=1.8, label=f"Original (Sector {sector})")
    ax.fill(orig_x[:-1], orig_y[:-1], color="#1f77b4", alpha=0.12)
    _draw_outside_stroke(
        ax,
        orig_quads,
        color="#1f77b4",
        alpha=0.35,
        label=f"Projected stroke ({thickness})",
    )

    # Opposite leg border highlight
    p_base_end, p_opp_top = orig_verts[1], orig_verts[2]
    ax.plot(
        [p_base_end[0], p_opp_top[0]],
        [p_base_end[1], p_opp_top[1]],
        color="#d62728",
        linewidth=2.5,
        label=f"Opposite leg ({leg_y})",
    )

    # Mirrored and flipped triangle + projected outside edge stroke
    ax.plot(mf_x, mf_y, color="#2ca02c", linewidth=1.8, label="Mirrored & Flipped")
    ax.fill(mf_x[:-1], mf_y[:-1], color="#2ca02c", alpha=0.12)
    _draw_outside_stroke(ax, mf_quads, color="#2ca02c", alpha=0.35)

    # Plot discrete cell centers
    if discrete_pts:
        dx = [pt[0] + 0.5 for pt in discrete_pts]
        dy = [pt[1] + 0.5 for pt in discrete_pts]
        ax.scatter(dx, dy, s=14, color="#222222", alpha=0.55, zorder=4, label="Discrete points")

    # Annotate angles on original triangle
    p_origin = orig_verts[0]
    ax.text(
        p_origin[0] + 0.15 * sx * leg_x,
        p_origin[1] + 0.08 * sy * leg_y,
        f"{angle_origin_deg:.1f}°",
        color="#1f77b4",
        fontweight="bold",
        fontsize=9.5,
    )
    ax.text(
        p_base_end[0] - 0.25 * sx * leg_x,
        p_base_end[1] + 0.08 * sy * leg_y,
        "90°",
        color="#1f77b4",
        fontweight="bold",
        fontsize=9.5,
    )
    ax.text(
        p_opp_top[0] - 0.30 * sx * leg_x,
        p_opp_top[1] - 0.18 * sy * leg_y,
        f"{angle_top_deg:.1f}°",
        color="#1f77b4",
        fontweight="bold",
        fontsize=9.5,
    )

    # Configure finite grid
    ax.set_xlim(grid_min_x, grid_max_x)
    ax.set_ylim(grid_min_y, grid_max_y)
    ax.set_xticks(range(grid_min_x, grid_max_x + 1))
    ax.set_yticks(range(grid_min_y, grid_max_y + 1))
    ax.grid(True, which="both", linestyle="--", linewidth=0.6, alpha=0.7)
    ax.set_aspect("equal", adjustable="box")

    ax.set_title(f"Projected Stroke & Discretized Right Triangle — Sector {sector}")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.legend(loc="best", fontsize=8.5)

    plt.tight_layout()
    plt.show()

    return angle_origin_deg, angle_right_deg, angle_top_deg


if __name__ == "__main__":
    leg_x = float(input("Enter base leg length: "))
    leg_y = float(input("Enter opposite leg length: "))
    thickness = float(input("Enter outside edge stroke thickness (e.g., 0.5): "))
    chosen_sector = 1  # First sector

    a1, a2, a3 = solve_and_plot_sector_triangle(
        leg_x, leg_y, sector=chosen_sector, thickness=thickness
    )
    print(f"\nSector {chosen_sector} — Origin angle: {a1:.2f}°, Right angle: {a2:.2f}°, Top angle: {a3:.2f}°")