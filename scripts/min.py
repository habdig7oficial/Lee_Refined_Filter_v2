import math


def orient(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    return (px - bx) * (ay - by) - (ax - bx) * (py - by)


def in_tri(
    px: float,
    py: float,
    v0: tuple[float, float],
    v1: tuple[float, float],
    v2: tuple[float, float],
    eps: float = 1e-9,
) -> bool:
    d0 = orient(px, py, v0[0], v0[1], v1[0], v1[1])
    d1 = orient(px, py, v1[0], v1[1], v2[0], v2[1])
    d2 = orient(px, py, v2[0], v2[1], v0[0], v0[1])
    return not (min(d0, d1, d2) < -eps and max(d0, d1, d2) > eps)


def stroke_quads(
    verts: list[tuple[float, float]], thickness: float
) -> list[list[tuple[float, float]]]:
    if thickness <= 0:
        return []
    cx = sum(x for x, _ in verts) / 3.0
    cy = sum(y for _, y in verts) / 3.0
    n = 3
    dirs, normals = [], []
    for i in range(n):
        ax, ay = verts[i]
        bx, by = verts[(i + 1) % n]
        length = math.hypot(bx - ax, by - ay)
        tx, ty = (bx - ax) / length, (by - ay) / length
        dirs.append((tx, ty))
        mx, my = 0.5 * (ax + bx), 0.5 * (ay + by)
        cand = (ty, -tx)
        if cand[0] * (mx - cx) + cand[1] * (my - cy) < 0:
            cand = (-ty, tx)
        normals.append(cand)

    corners = []
    for i in range(n):
        vx, vy = verts[i]
        pnx, pny = normals[(i - 1) % n]
        pdx, pdy = dirs[(i - 1) % n]
        cnx, cny = normals[i]
        cdx, cdy = dirs[i]
        pax, pay = vx + thickness * pnx, vy + thickness * pny
        pbx, pby = vx + thickness * cnx, vy + thickness * cny
        denom = pdx * cdy - pdy * cdx
        if abs(denom) < 1e-9:
            corners.append((0.5 * (pax + pbx), 0.5 * (pay + pby)))
        else:
            t = ((pbx - pax) * cdy - (pby - pay) * cdx) / denom
            corners.append((pax + t * pdx, pay + t * pdy))

    return [
        [verts[i], verts[(i + 1) % n], corners[(i + 1) % n], corners[i]]
        for i in range(n)
    ]


def discrete_triangle_points(
    leg_x: float,
    leg_y: float,
    thickness: float = 0.5,
    sx: float = 1.0,
    sy: float = 1.0,
    step: float = 1.0,
) -> list[tuple[float, float, str]]:
    v0 = (0.0, 0.0)
    v1 = (sx * leg_x, 0.0)
    v2 = (sx * leg_x, sy * leg_y)
    verts = [v0, v1, v2]
    quads = stroke_quads(verts, thickness)

    xs = [x for x, _ in verts] + [x for q in quads for x, _ in q] + [0.0]
    ys = [y for _, y in verts] + [y for q in quads for _, y in q] + [0.0]
    x_min = math.floor((min(xs) - step) / step) * step
    x_max = math.ceil((max(xs) + step) / step) * step
    y_min = math.floor((min(ys) - step) / step) * step
    y_max = math.ceil((max(ys) + step) / step) * step

    nx = round((x_max - x_min) / step)
    ny = round((y_max - y_min) / step)

    points: list[tuple[float, float, str]] = []
    for j in range(ny - 1, -1, -1):
        py = y_min + (j + 0.5) * step
        row = []
        for i in range(nx):
            px = x_min + (i + 0.5) * step
            on_stroke = any(
                in_tri(px, py, q[0], q[1], q[2]) or in_tri(px, py, q[0], q[2], q[3])
                for q in quads
            )
            inside = in_tri(px, py, v0, v1, v2)
            if on_stroke:
                sym, kind = "#", "stroke"
            elif inside:
                sym, kind = "T", "triangle"
            else:
                sym, kind = ".", "empty"
            row.append(sym)
            if kind != "empty":
                points.append((round(px, 4), round(py, 4), kind))
        print(" ".join(row))

    return points


if __name__ == "__main__":
    pts = discrete_triangle_points(leg_x=5.5, leg_y=5.5, thickness=1)
    print(f"\nActive discrete points ({len(pts)}):")
    for pt in pts:
        print(pt)