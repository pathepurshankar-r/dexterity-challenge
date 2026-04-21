"""Local game simulator — plays packing episodes against a fixed box sequence.

Mirrors dev-mode API behaviour: placements are accepted at the exact
(position, orientation) sent (no physics settling), and rejected only when
they leave the truck or intersect an existing box. Pass
``enforce_stability=True`` for an approximate compete-mode sim.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import numpy as np

from src.geometry.orientations import ORIENTATIONS, Orientation, Quaternion
from src.sim.density import density as density_formula
from src.sim.heightmap import Heightmap
from src.sim.stability import is_stable


class PlacementError(Exception):
    """Raised when a placement cannot be applied (out-of-bounds, overlap, unstable)."""


@dataclass
class PlacedBox:
    id: str
    dimensions: tuple[float, float, float]  # body-frame dims
    position: tuple[float, float, float]  # world centre
    orientation_wxyz: tuple[float, float, float, float]
    world_dims: tuple[float, float, float]  # AABB extents in world frame

    def aabb(self) -> tuple[float, float, float, float, float, float]:
        cx, cy, cz = self.position
        dx, dy, dz = self.world_dims
        return (
            cx - dx / 2,
            cy - dy / 2,
            cz - dz / 2,
            cx + dx / 2,
            cy + dy / 2,
            cz + dz / 2,
        )


@dataclass
class SimState:
    heightmap: Heightmap = field(default_factory=Heightmap)
    placed_boxes: list[PlacedBox] = field(default_factory=list)
    max_x_reached: float = 0.0
    sum_volume: float = 0.0

    @property
    def density(self) -> float:
        return density_formula(
            self.sum_volume,
            self.max_x_reached,
            self.heightmap.width_m,
            self.heightmap.height_m,
        )


def orientation_from_quat(
    quat: Quaternion | list[float],
    *,
    max_angle_rad: float = 0.087,  # ~5 degrees — tight for in-sim use
    snap_to_nearest: bool = False,
) -> Orientation | None:
    """Match a wxyz quaternion to one of the 6 canonical axis-aligned orientations.

    Uses the rotation-angle metric (``2·acos(|q·oq|)``) rather than
    componentwise tolerance, so near-identity quaternions with small
    rotational jitter (e.g. physics settling) map cleanly to the right
    canonical orientation.

    * ``max_angle_rad`` — acceptance threshold in radians; quaternions
      beyond this angle from every canonical return ``None``.
    * ``snap_to_nearest=True`` — always return the closest canonical,
      even past the threshold. Use when reconstructing state from
      compete-mode settled positions (cascades can impose large
      rotations that still need *some* AABB representation in the sim).
    """
    q = np.array(quat, dtype=float)
    norm = float(np.linalg.norm(q))
    if norm < 1e-9:
        return None
    q /= norm
    best: Orientation | None = None
    best_sim = -1.0
    for o in ORIENTATIONS:
        oq = np.array(o.quaternion, dtype=float)
        # |q · oq| = cos(angle/2); handles q and -q naturally.
        sim = abs(float(np.dot(q, oq)))
        if sim > best_sim:
            best_sim = sim
            best = o
    if snap_to_nearest:
        return best
    threshold = float(np.cos(max_angle_rad / 2))
    return best if best_sim >= threshold else None


def apply_placement(
    state: SimState,
    box_id: str,
    dimensions: tuple[float, float, float] | list[float],
    position: tuple[float, float, float] | list[float],
    orientation_wxyz: Quaternion | list[float],
    *,
    enforce_stability: bool = False,
    bounds_tol_m: float = 1e-6,
    settle_noise_sigma: tuple[float, float, float] | None = None,
    rng: "np.random.Generator | None" = None,
) -> PlacedBox:
    """Apply a placement in-place. Raises PlacementError on any violation.

    ``bounds_tol_m`` widens the truck-bound and overlap checks. Dev-mode
    parity replay uses the default (1 µm), compete-mode physics-settled
    replay passes ``bounds_tol_m=5e-3`` (5 mm) to tolerate the contact slop
    the real physics engine introduces — a settled box can sit 3 – 5 mm
    below the floor or fractionally embed into a neighbour without being
    physically unstable.
    """
    orient = orientation_from_quat(orientation_wxyz)
    if orient is None:
        raise PlacementError(
            f"orientation {list(orientation_wxyz)} is not one of the 6 canonical rotations"
        )
    body = (float(dimensions[0]), float(dimensions[1]), float(dimensions[2]))
    wdx, wdy, wdz = orient.rotated_dims(body)

    cx, cy, cz = (float(position[0]), float(position[1]), float(position[2]))
    if settle_noise_sigma is not None:
        if rng is None:
            rng = np.random.default_rng()
        sx, sy, sz = settle_noise_sigma
        cx += float(rng.normal(0.0, sx))
        cy += float(rng.normal(0.0, sy))
        cz += float(rng.normal(0.0, sz))
    x0, y0, z0 = cx - wdx / 2, cy - wdy / 2, cz - wdz / 2
    x1, y1, z1 = cx + wdx / 2, cy + wdy / 2, cz + wdz / 2

    hm = state.heightmap
    eps = bounds_tol_m
    if x0 < -eps or x1 > hm.depth_m + eps:
        raise PlacementError(
            f"box x-extent [{x0:.4f}, {x1:.4f}] outside truck depth [0, {hm.depth_m}]"
        )
    if y0 < -eps or y1 > hm.width_m + eps:
        raise PlacementError(
            f"box y-extent [{y0:.4f}, {y1:.4f}] outside truck width [0, {hm.width_m}]"
        )
    if z0 < -eps or z1 > hm.height_m + eps:
        raise PlacementError(
            f"box z-extent [{z0:.4f}, {z1:.4f}] outside truck height [0, {hm.height_m}]"
        )

    current_top = hm.top_in_rect(x0, y0, x1, y1)
    if z0 + eps < current_top:
        raise PlacementError(
            f"box base z0={z0:.4f} is below current top={current_top:.4f} — would overlap"
        )

    if enforce_stability and not is_stable(hm, x0, y0, x1, y1, z0):
        raise PlacementError(f"unstable: COM not inside support hull at z0={z0:.4f}")

    hm.place(x0, y0, x1, y1, z1)
    if x1 > state.max_x_reached:
        state.max_x_reached = x1
    state.sum_volume += body[0] * body[1] * body[2]
    placed = PlacedBox(
        id=str(box_id),
        dimensions=body,
        position=(cx, cy, cz),
        orientation_wxyz=tuple(float(v) for v in orientation_wxyz),  # type: ignore[arg-type]
        world_dims=(wdx, wdy, wdz),
    )
    state.placed_boxes.append(placed)
    return placed


Policy = Callable[
    [dict, dict | None, SimState],
    tuple[tuple[float, float, float], Quaternion] | None,
]


def run_episode(
    box_sequence: Iterable[dict[str, Any]],
    policy: Policy,
    *,
    enforce_stability: bool = False,
    stop_policy: Callable[[SimState], bool] | None = None,
) -> tuple[SimState, str]:
    """Play a single packing episode locally.

    ``policy(current_box, next_box, state)`` returns ``(position, quaternion)``
    or ``None`` to request early /stop. Returns ``(final_state, termination_reason)``
    where reason is one of ``completed | player_stop | unstable``.
    """
    state = SimState()
    boxes = list(box_sequence)
    for idx, box in enumerate(boxes):
        next_box = boxes[idx + 1] if idx + 1 < len(boxes) else None
        action = policy(box, next_box, state)
        if action is None:
            return state, "player_stop"
        pos, quat = action
        try:
            apply_placement(
                state,
                box["id"],
                box["dimensions"],
                pos,
                quat,
                enforce_stability=enforce_stability,
            )
        except PlacementError:
            if enforce_stability:
                return state, "unstable"
            raise
        if stop_policy is not None and stop_policy(state):
            return state, "player_stop"
    return state, "completed"
