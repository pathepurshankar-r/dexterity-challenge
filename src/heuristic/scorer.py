"""Multi-criteria scorer for Extreme-Points candidate placements.

Each candidate is evaluated on eight features — see ``compute_features`` —
and combined into a single score by a weighted sum (``score``). Weights
come from ``configs/heuristic.yaml`` (loaded by the caller) and are tuned
in Phase 4 by ``scripts/tune_weights.py``.

Features live on [0, 1] (signed on a couple, as noted) so the weights
meaningfully express relative importance without per-game re-scaling.

A candidate is **rejected** (score=None) if its support_fraction is below
``support_threshold``. This is the primary compete-mode safety net —
reject cantilevers before physics does.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from src.geometry.extreme_points import Candidate
from src.sim.heightmap import DEFAULT_SUPPORT_TOL_M
from src.sim.simulator import SimState


FEATURE_NAMES: tuple[str, ...] = (
    "surface_contact",
    "wasted_volume",
    "support",
    "height_variance",
    "corner_bonus",
    "low_z_bonus",
    "front_anchor",
    "next_box_fit",
)

WALL_TOL = 5e-3  # 5 mm — touching a wall for scoring purposes


def compute_features(
    state: SimState,
    candidate: Candidate,
    next_box_dims: tuple[float, float, float] | None = None,
    tol_support_m: float = DEFAULT_SUPPORT_TOL_M,
) -> dict[str, float]:
    hm = state.heightmap
    x0, y0, z0, x1, y1, z1 = candidate.aabb
    wdx, wdy, wdz = candidate.world_dims

    # ---- bottom support ----
    if z0 <= WALL_TOL:
        support = 1.0  # on the floor
    else:
        support = hm.support_fraction(x0, y0, x1, y1, z0, tol_m=tol_support_m)

    # ---- wall contacts (floor counts as a wall when z0 ≈ 0) ----
    walls = 0
    if z0 <= WALL_TOL:
        walls += 1
    if x0 <= WALL_TOL:
        walls += 1
    if y0 <= WALL_TOL:
        walls += 1
    if x1 >= hm.depth_m - WALL_TOL:
        walls += 1
    if y1 >= hm.width_m - WALL_TOL:
        walls += 1

    # ---- surface_contact: weighted mean of bottom support + side-wall / side-box contact ----
    bottom_area = wdx * wdy
    total_area = 2 * (wdx * wdy + wdy * wdz + wdx * wdz) - wdx * wdy  # 5 non-top faces
    contact_area = support * bottom_area
    # Side-face contacts — only walls (cheap). Ignoring side-box contact (heightmap can't answer).
    if x0 <= WALL_TOL:
        contact_area += wdy * wdz
    if x1 >= hm.depth_m - WALL_TOL:
        contact_area += wdy * wdz
    if y0 <= WALL_TOL:
        contact_area += wdx * wdz
    if y1 >= hm.width_m - WALL_TOL:
        contact_area += wdx * wdz
    surface_contact = min(1.0, contact_area / total_area) if total_area > 0 else 0.0

    # ---- wasted volume: unreachable gaps under the box ----
    cells = hm._cells(x0, y0, x1, y1)  # noqa: SLF001 — intentional cell math
    i0, j0, i1, j1 = cells
    if i1 > i0 and j1 > j0:
        below = hm.grid[i0:i1, j0:j1]
        gap = np.maximum(0.0, z0 - below)
        # Only count "real" gaps (> 1 cm), and only where the cell doesn't already
        # touch the base (otherwise it's support, not waste).
        gap_volume = float((gap * (gap > tol_support_m)).sum()) * hm.resolution_m * hm.resolution_m
    else:
        gap_volume = 0.0
    # Normalise by truck volume to keep feature ~[0, 1]
    truck_volume = hm.depth_m * hm.width_m * hm.height_m
    wasted_volume = gap_volume / truck_volume

    # ---- height variance (signed; negative == placement raises variance) ----
    # Cheap proxy: delta between new top (z1) and current mean heightmap level.
    current_mean = float(hm.grid.mean())
    height_variance = -(z1 - current_mean) / hm.height_m

    # ---- corner bonus ----
    corner_bonus = 1.0 if walls >= 2 else 0.0

    # ---- low-z bonus ----
    low_z_bonus = 1.0 - z0 / hm.height_m

    # ---- front-anchoring bonus ----
    # Encourage placing near the current "front" of the pack (smallest-x occupied
    # column). If nothing's placed, front = 0 (prefer the front wall).
    occupied_cols = (hm.grid > 0).any(axis=1)
    if occupied_cols.any():
        front_cell = int(occupied_cols.argmax())
        front_x_m = front_cell * hm.resolution_m
    else:
        front_x_m = 0.0
    front_anchor = 1.0 - min(1.0, abs(x0 - front_x_m) / hm.depth_m)

    # ---- next-box fit ----
    # Cheap proxy: after this placement, would the next box fit anywhere at low z?
    # A simple signal: does the new top (z1) leave room for the next box in *any*
    # orientation? 1 if yes, 0 if no.
    next_box_fit = 0.0
    if next_box_dims is not None:
        nd_min = min(next_box_dims)
        # If the min dim of the next box can fit under the ceiling when stacked
        # on our new placement, give credit.
        next_box_fit = 1.0 if (z1 + nd_min) <= hm.height_m else 0.0

    return {
        "surface_contact": surface_contact,
        "wasted_volume": wasted_volume,
        "support": support,
        "height_variance": height_variance,
        "corner_bonus": corner_bonus,
        "low_z_bonus": low_z_bonus,
        "front_anchor": front_anchor,
        "next_box_fit": next_box_fit,
    }


def score(features: dict[str, float], weights: dict[str, float]) -> float:
    """Weighted linear combination. Features with a `wasted_volume`-style sign
    convention are negated at their weight (i.e. pass the weight as a positive
    number in the config, the scorer flips it internally).
    """
    total = 0.0
    # Positive-good features
    for k in ("surface_contact", "support", "corner_bonus", "low_z_bonus",
              "front_anchor", "next_box_fit"):
        total += weights.get(k, 0.0) * features.get(k, 0.0)
    # Negative-good (higher is worse)
    total -= weights.get("wasted_volume", 0.0) * features.get("wasted_volume", 0.0)
    # Signed feature (height_variance is already signed in compute_features)
    total += weights.get("height_variance", 0.0) * features.get("height_variance", 0.0)
    return total


def rank_candidates(
    state: SimState,
    candidates: list[Candidate],
    weights: dict[str, float],
    *,
    support_threshold: float,
    next_box_dims: tuple[float, float, float] | None = None,
    max_candidates: int | None = 64,
) -> list[tuple[float, Candidate, dict[str, float]]]:
    """Return candidates ranked by score (highest first). Candidates with
    support below ``support_threshold`` are filtered out.

    ``max_candidates`` pre-filters by a DBLF cheap sort (lowest z_base →
    smallest x → smallest y) before full feature computation. On real
    dev-mode box sequences the EP set grows to 1000+ late in a game, and
    scoring all of them makes per-placement time prohibitive — pre-filtering
    to the ~top 64 DBLF-preferred candidates is a cheap win that keeps
    search in the same neighbourhood DBLF already does well in.
    """
    if max_candidates is not None and len(candidates) > max_candidates:
        candidates = sorted(
            candidates, key=lambda c: (c.aabb[2], c.aabb[0], c.aabb[1])
        )[:max_candidates]
    ranked: list[tuple[float, Candidate, dict[str, float]]] = []
    for c in candidates:
        feats = compute_features(state, c, next_box_dims=next_box_dims)
        if feats["support"] < support_threshold:
            continue
        s = score(feats, weights)
        ranked.append((s, c, feats))
    ranked.sort(key=lambda t: t[0], reverse=True)
    return ranked
