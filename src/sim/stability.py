"""Approximate stability check — a conservative stand-in for compete-mode physics.

A placement is stable if the projection of the box's centre of mass (its
geometric centre, assuming uniform density) onto the base plane lies inside
the convex hull of the supporting cells. Supporting cells are those whose
current top-of-stack is within a small tolerance of the box's proposed base z.

Parity tests (Phase 2 gate) use dev mode, which skips physics, so this check
is not used for parity — it's a conservative approximation used by the
heuristic scorer in Phase 4 and the RL env in Phase 6.
"""
from __future__ import annotations

import numpy as np

from src.sim.heightmap import DEFAULT_SUPPORT_TOL_M, Heightmap


DEFAULT_SUPPORT_MIN = 0.80
DEFAULT_OVERHANG_MAX = 0.20


def is_stable_strict(
    heightmap: Heightmap,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z_base: float,
    tol_m: float = DEFAULT_SUPPORT_TOL_M,
    support_min: float = DEFAULT_SUPPORT_MIN,
    overhang_max: float = DEFAULT_OVERHANG_MAX,
) -> tuple[bool, str]:
    """Three-condition stability check used during RL training.

    Returns ``(is_stable, reason)`` where reason is one of:

    * ``ok``
    * ``floor`` — box sits on the floor (always stable)
    * ``insufficient_support`` — support fraction < ``support_min``
    * ``com_outside_hull`` — COM projection outside support hull
    * ``no_support_cells`` — zero supporting cells found
    * ``overhang_x`` / ``overhang_y`` — support footprint doesn't reach
      within ``overhang_max * min(box_length, box_width)`` of each side

    Strict checks reject more placements than the real physics engine
    would, which is the correct direction for a safety filter — we want
    the policy to avoid marginal placements that *might* cascade under
    real physics.
    """
    if z_base <= tol_m:
        return True, "floor"

    support_frac = heightmap.support_fraction(x0, y0, x1, y1, z_base, tol_m)
    if support_frac < support_min:
        return False, "insufficient_support"

    if not is_stable(heightmap, x0, y0, x1, y1, z_base, tol_m):
        return False, "com_outside_hull"

    mask = heightmap.support_mask(x0, y0, x1, y1, z_base, tol_m)
    if mask.size == 0 or not mask.any():
        return False, "no_support_cells"

    ii, jj = np.where(mask)
    res = heightmap.resolution_m
    supp_x_min = x0 + int(ii.min()) * res
    supp_x_max = x0 + (int(ii.max()) + 1) * res
    supp_y_min = y0 + int(jj.min()) * res
    supp_y_max = y0 + (int(jj.max()) + 1) * res

    box_len = x1 - x0
    box_wid = y1 - y0
    max_overhang = overhang_max * min(box_len, box_wid)

    if (supp_x_min - x0) > max_overhang or (x1 - supp_x_max) > max_overhang:
        return False, "overhang_x"
    if (supp_y_min - y0) > max_overhang or (y1 - supp_y_max) > max_overhang:
        return False, "overhang_y"
    return True, "ok"


def is_stable_o4m(
    heightmap: Heightmap,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z_base: float,
    box_weight: float = 0.0,
    min_weight_below: float | None = None,
    tol_m: float = DEFAULT_SUPPORT_TOL_M,
    support_min: float = 0.66,
    weight_ratio_max: float = 3.0,
) -> tuple[bool, str]:
    """O4M-SP paper stability filter.

    Two conditions (both must pass):
    1. support_fraction >= support_min (default 0.66)
    2. box_weight <= weight_ratio_max * min_weight_below when weight info provided

    Returns ``(is_stable, reason)`` where reason ∈ ``{ok, floor,
    insufficient_support, weight_ratio_exceeded}``.
    """
    if z_base <= tol_m:
        return True, "floor"

    support_frac = heightmap.support_fraction(x0, y0, x1, y1, z_base, tol_m)
    if support_frac < support_min:
        return False, "insufficient_support"

    if min_weight_below is not None and min_weight_below > 0.0:
        if box_weight > weight_ratio_max * min_weight_below:
            return False, "weight_ratio_exceeded"

    return True, "ok"


def is_stable(
    heightmap: Heightmap,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z_base: float,
    tol_m: float = DEFAULT_SUPPORT_TOL_M,
) -> bool:
    """True iff the geometric centre of the box footprint projects inside the
    convex hull of the supporting cells.

    Boxes with ``z_base <= tol_m`` are treated as resting on the floor — always
    stable.
    """
    if z_base <= tol_m:
        return True

    mask = heightmap.support_mask(x0, y0, x1, y1, z_base, tol_m)
    if mask.size == 0 or not mask.any():
        return False
    if mask.all():
        return True  # every cell supports → COM trivially inside

    com_x = 0.5 * (x0 + x1)
    com_y = 0.5 * (y0 + y1)

    # Collect cell-centre coordinates for all supporting cells.
    ii, jj = np.where(mask)
    res = heightmap.resolution_m
    cx = x0 + (ii + 0.5) * res
    cy = y0 + (jj + 0.5) * res
    pts = list({(float(a), float(b)) for a, b in zip(cx, cy)})

    hull = _convex_hull_2d(pts)
    return _point_in_convex_polygon(hull, com_x, com_y)


# -------- geometry helpers --------


def _convex_hull_2d(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Andrew's monotone chain. Returns CCW hull vertices (no duplicate closing point).

    Degenerate cases (<3 distinct points, or all collinear) are returned as-is.
    """
    pts = sorted(set(pts))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _point_in_convex_polygon(
    hull: list[tuple[float, float]], px: float, py: float, eps: float = 1e-9
) -> bool:
    """CCW-oriented convex polygon containment, with boundary inclusive."""
    n = len(hull)
    if n == 0:
        return False
    if n == 1:
        return abs(hull[0][0] - px) <= eps and abs(hull[0][1] - py) <= eps
    if n == 2:
        (x1, y1), (x2, y2) = hull
        c = (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)
        if abs(c) > eps:
            return False
        t_num = (px - x1) * (x2 - x1) + (py - y1) * (y2 - y1)
        t_den = (x2 - x1) ** 2 + (y2 - y1) ** 2
        return -eps <= t_num <= t_den + eps
    for i in range(n):
        x1, y1 = hull[i]
        x2, y2 = hull[(i + 1) % n]
        if (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1) < -eps:
            return False
    return True
