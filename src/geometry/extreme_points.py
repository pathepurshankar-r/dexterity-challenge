"""Extreme-Points candidate generator for 3-D bin packing.

Reference: Crainic, Perboli, Tadei (2008), "Extreme Point-Based Heuristics
for Three-Dimensional Bin Packing."

For each placed box, the three "forward" corners of its AABB become new
extreme points — anchors where a future box can be placed with its
lower-left-front corner snapped to the EP. Candidates are the Cartesian
product of EPs × 6 orientations, filtered by fit-in-truck and
non-overlap-with-existing-stack (the base z is snapped to the current
top-of-stack in the footprint — "gravity fall").

This MVP implementation skips the paper's corner-projection refinement.
That's a Phase-4 upgrade if the simple version caps density prematurely.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.geometry.orientations import ORIENTATIONS, Orientation

if TYPE_CHECKING:
    from src.sim.simulator import SimState


ExtremePoint = tuple[float, float, float]
AABB = tuple[float, float, float, float, float, float]


@dataclass(frozen=True)
class Candidate:
    ep: ExtremePoint
    orientation: Orientation
    world_dims: tuple[float, float, float]
    aabb: AABB  # (x0, y0, z0, x1, y1, z1) — z0 is the *snapped* base, not ep[2]
    position: tuple[float, float, float]  # world centre (what gets sent as `position` to API)


def initial_eps() -> list[ExtremePoint]:
    return [(0.0, 0.0, 0.0)]


def update_eps_for_new_box(
    eps: list[ExtremePoint], placed_aabb: AABB, tol: float = 1e-9
) -> list[ExtremePoint]:
    """Remove EPs strictly inside the new placement's volume and add its three
    forward corners. Result is deduplicated while preserving order.
    """
    x0, y0, z0, x1, y1, z1 = placed_aabb
    kept: list[ExtremePoint] = []
    for ep in eps:
        ex, ey, ez = ep
        if (x0 + tol < ex < x1 - tol
                and y0 + tol < ey < y1 - tol
                and z0 + tol < ez < z1 - tol):
            continue  # strictly inside → consumed
        kept.append(ep)
    for new_ep in ((x1, y0, z0), (x0, y1, z0), (x0, y0, z1)):
        if new_ep not in kept:
            kept.append(new_ep)
    return kept


def derive_eps_from_state(state: "SimState") -> list[ExtremePoint]:
    """Rebuild the EP set from scratch by replaying the placement history."""
    eps = initial_eps()
    for box in state.placed_boxes:
        eps = update_eps_for_new_box(eps, box.aabb())
    return eps


def generate_candidates(
    state: "SimState",
    box_dimensions: tuple[float, float, float] | list[float],
    eps: list[ExtremePoint] | None = None,
    tol: float = 1e-9,
) -> list[Candidate]:
    """Return every valid (EP × orientation) placement for the given box.

    Valid means: footprint fits in truck depth/width; base_z (snapped to
    current top-of-stack) plus height fits under the ceiling. Deduplicated
    across orientations that yield identical world dims (e.g. cubes).
    """
    if eps is None:
        eps = derive_eps_from_state(state)

    hm = state.heightmap
    out: list[Candidate] = []
    seen: set[tuple] = set()

    for ex, ey, ez in eps:
        if ex < -tol or ey < -tol:
            continue
        for orient in ORIENTATIONS:
            wdx, wdy, wdz = orient.rotated_dims(tuple(box_dimensions))
            key = (round(ex, 6), round(ey, 6), round(ez, 6),
                   round(wdx, 6), round(wdy, 6), round(wdz, 6))
            if key in seen:
                continue
            x1 = ex + wdx
            y1 = ey + wdy
            if x1 > hm.depth_m + tol:
                continue
            if y1 > hm.width_m + tol:
                continue
            current_top = hm.top_in_rect(ex, ey, x1, y1)
            base_z = max(ez, current_top)
            z1 = base_z + wdz
            if z1 > hm.height_m + tol:
                continue
            seen.add(key)
            out.append(
                Candidate(
                    ep=(ex, ey, ez),
                    orientation=orient,
                    world_dims=(wdx, wdy, wdz),
                    aabb=(ex, ey, base_z, x1, y1, z1),
                    position=(ex + wdx / 2, ey + wdy / 2, base_z + wdz / 2),
                )
            )
    return out
