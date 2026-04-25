"""Gymnasium environment for the Dexterity packing challenge.

State representation follows O4M-SP (One4Many-StablePacker) with Dexterity-
specific adaptations for the online (one-box-at-a-time) setting.

Observation
-----------
  bin_matrix        : (N_BIN_ROWS, 7) float32
      Row 0 = truck floor pseudo-box (full footprint at z=0)
      Rows 1..n = placed boxes; zero-padded thereafter
      Each row: [cx/2.0, cy/2.6, cz/2.75, dx/2.0, dy/2.6, dz/2.75, w/W_MAX]
  item_features     : (5,) float32
      [l/2.0, w_dim/2.6, h/2.75, weight/W_MAX, volume/TRUCK_VOL]
  candidate_features: (MAX_CANDS, 7) float32
      [cx, cy, cz, dx, dy, dz, ori_idx/5] normalised; row i = action i
  action_mask       : (MAX_CANDS,) bool   — True = valid placement
  scalars           : (3,) float32
      [current_density, max_x/2.0, boxes_remaining/seq_len]

Action
------
  Discrete(MAX_CANDS): index into the stability-filtered EP candidate list,
  sorted by (z, x, y) and padded to MAX_CANDS (invalid slots are masked out).
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from src.geometry.extreme_points import (
    Candidate,
    ExtremePoint,
    generate_candidates,
    initial_eps,
    update_eps_for_new_box,
)
from src.geometry.orientations import ORIENTATIONS
from src.rl.rewards import RewardConfig, compute_reward
from src.sim.simulator import SimState, apply_placement
from src.sim.stability import is_stable_o4m


MAX_CANDS = 480        # 80 EPs × 6 orientations upper bound
MAX_PLACED = 60        # boxes tracked in bin_matrix (beyond this, old rows overwritten)
N_BIN_ROWS = MAX_PLACED + 1  # +1 for floor pseudo-row

TRUCK_X = 2.0
TRUCK_Y = 2.6
TRUCK_Z = 2.75
TRUCK_VOL = TRUCK_X * TRUCK_Y * TRUCK_Z
W_MAX = 24.0           # ceiling weight for normalisation (box pool max ≈ 23.7 kg)

BOX_POOL_PATH = Path("data/box_distribution.jsonl")

# Measured settle noise (configs/settle_noise_measured.json) — σ in metres
DEFAULT_SETTLE_SIGMA = (0.0032, 0.0029, 0.0045)


@dataclass
class BoxSpec:
    box_id: str
    dims: tuple[float, float, float]   # body-frame (x, y, z)
    weight: float


def _load_box_pool(path: Path = BOX_POOL_PATH) -> list[BoxSpec]:
    specs: list[BoxSpec] = []
    with path.open() as fh:
        for line in fh:
            row = json.loads(line)
            dims = row["dimensions"]
            specs.append(BoxSpec(
                box_id=str(row["id"]),
                dims=(float(dims[0]), float(dims[1]), float(dims[2])),
                weight=float(row.get("weight", 0.0)),
            ))
    return specs


@dataclass
class EnvConfig:
    reward: RewardConfig = field(default_factory=RewardConfig)
    seq_len: int = 300
    support_min: float = 0.85
    weight_ratio_max: float = 3.0
    use_weight_constraint: bool = True
    use_settle_noise: bool = True
    seed: int | None = None


class DexterityPackingEnv(gym.Env):
    """Online 3-D bin packing env for the Dexterity Foresight challenge."""

    metadata = {"render_modes": []}

    def __init__(self, cfg: EnvConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or EnvConfig()
        self._box_pool: list[BoxSpec] = _load_box_pool()
        self._weight_map: dict[str, float] = {b.box_id: b.weight for b in self._box_pool}

        self.observation_space = spaces.Dict({
            "bin_matrix": spaces.Box(
                low=0.0, high=1.0, shape=(N_BIN_ROWS, 7), dtype=np.float32
            ),
            "item_features": spaces.Box(
                low=0.0, high=1.0, shape=(5,), dtype=np.float32
            ),
            "candidate_features": spaces.Box(
                low=0.0, high=1.1, shape=(MAX_CANDS, 7), dtype=np.float32
            ),
            "action_mask": spaces.Box(
                low=0, high=1, shape=(MAX_CANDS,), dtype=bool
            ),
            "scalars": spaces.Box(
                low=0.0, high=1.0, shape=(3,), dtype=np.float32
            ),
        })
        self.action_space = spaces.Discrete(MAX_CANDS)

        self._state: SimState = SimState()
        self._queue: list[BoxSpec] = []
        self._candidates: list[_CV] = []
        self._step_count: int = 0
        self._eps: list[ExtremePoint] = initial_eps()
        self._rng = random.Random(self.cfg.seed)
        self._np_rng = np.random.default_rng(self.cfg.seed)

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[dict, dict]:
        if seed is not None:
            self._rng = random.Random(seed)
            self._np_rng = np.random.default_rng(seed)

        self._state = SimState()
        pool = list(self._box_pool)
        self._rng.shuffle(pool)
        self._queue = pool[: self.cfg.seq_len]
        self._step_count = 0
        self._eps = initial_eps()
        self._candidates = self._build_candidates()
        return self._build_obs(), {}

    def step(self, action: int) -> tuple[dict, float, bool, bool, dict]:
        cv = self._candidates[action] if action < MAX_CANDS else None
        if cv is None or not cv.valid or cv.cand is None:
            return self._build_obs(), -1.0, True, False, {"reason": "invalid_action"}

        cand = cv.cand
        current_box = self._queue[0]

        prev_vol = self._state.sum_volume
        prev_max_x = self._state.max_x_reached
        prev_grid = self._state.heightmap.grid.copy()
        prev_density = self._state.density

        sigma = DEFAULT_SETTLE_SIGMA if self.cfg.use_settle_noise else None
        # bounds_tol_m matches the max settle noise (5 mm) so a noisy placement
        # at the truck boundary doesn't raise a spurious PlacementError
        btol = 5e-3 if sigma is not None else 1e-6
        try:
            apply_placement(
                self._state,
                box_id=current_box.box_id,
                dimensions=current_box.dims,
                position=cand.position,
                orientation_wxyz=cand.orientation.quaternion,
                settle_noise_sigma=sigma,
                rng=self._np_rng,
                bounds_tol_m=btol,
            )
        except Exception:
            return self._build_obs(), -1.0, True, False, {"reason": "placement_error"}

        # Incrementally update EP cache from the box that was just placed
        if self._state.placed_boxes:
            placed = self._state.placed_boxes[-1]
            self._eps = update_eps_for_new_box(self._eps, placed.aabb())

        self._queue.pop(0)
        self._step_count += 1

        reward = compute_reward(
            self.cfg.reward,
            prev_sum_volume=prev_vol,
            curr_sum_volume=self._state.sum_volume,
            prev_max_x=prev_max_x,
            curr_max_x=self._state.max_x_reached,
            prev_grid=prev_grid,
            curr_grid=self._state.heightmap.grid,
            prev_density=prev_density,
            curr_density=self._state.density,
        )

        done = len(self._queue) == 0
        if not done:
            self._candidates = self._build_candidates()
            if not any(cv.valid for cv in self._candidates):
                done = True

        info = {
            "density": self._state.density,
            "step": self._step_count,
            "boxes_remaining": len(self._queue),
        }
        return self._build_obs(), float(reward), done, False, info

    def action_masks(self) -> np.ndarray:
        """Return boolean mask array (required by MaskablePPO / gym_masks wrappers)."""
        mask = np.zeros(MAX_CANDS, dtype=bool)
        for i, cv in enumerate(self._candidates):
            if cv.valid:
                mask[i] = True
        return mask

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _build_candidates(self) -> list[_CV]:
        if not self._queue:
            return [_CV(None, False)] * MAX_CANDS

        box = self._queue[0]
        # Pass cached EPs so we don't replay placement history every step
        raw = generate_candidates(self._state, box.dims, eps=self._eps)
        raw.sort(key=lambda c: (round(c.aabb[2], 4), round(c.aabb[0], 4), round(c.aabb[1], 4)))
        raw = raw[:MAX_CANDS]

        # Cache placed AABBs + weights once per step — avoids aabb() recomputation
        # inside the inner _min_weight_in_footprint loop (was 21K calls/step)
        placed = self._state.placed_boxes
        placed_aabbs = [pb.aabb() for pb in placed]
        placed_weights = [self._weight_map.get(pb.id, 0.0) for pb in placed]

        result: list[_CV] = []
        for cand in raw:
            x0, y0, z0, x1, y1, z1 = cand.aabb
            min_wt = (
                _min_weight_in_footprint_cached(placed_aabbs, placed_weights, x0, y0, x1, y1, z0)
                if self.cfg.use_weight_constraint
                else None
            )
            ok, _ = is_stable_o4m(
                self._state.heightmap,
                x0, y0, x1, y1, z0,
                box_weight=box.weight,
                min_weight_below=min_wt,
                support_min=self.cfg.support_min,
                weight_ratio_max=self.cfg.weight_ratio_max,
            )
            result.append(_CV(cand, ok))

        while len(result) < MAX_CANDS:
            result.append(_CV(None, False))
        return result

    def _build_obs(self) -> dict[str, np.ndarray]:
        bin_matrix = np.zeros((N_BIN_ROWS, 7), dtype=np.float32)
        # Row 0: floor pseudo-box (full footprint, zero height)
        bin_matrix[0] = [1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0]

        for i, pb in enumerate(self._state.placed_boxes[:MAX_PLACED], start=1):
            cx, cy, cz = pb.position
            dx, dy, dz = pb.world_dims
            w = self._weight_map.get(pb.id, 0.0)
            bin_matrix[i] = [
                cx / TRUCK_X, cy / TRUCK_Y, cz / TRUCK_Z,
                dx / TRUCK_X, dy / TRUCK_Y, dz / TRUCK_Z,
                w / W_MAX,
            ]

        item_feats = np.zeros(5, dtype=np.float32)
        if self._queue:
            box = self._queue[0]
            lx, ly, lz = box.dims
            vol = lx * ly * lz
            item_feats[:] = [
                lx / TRUCK_X, ly / TRUCK_Y, lz / TRUCK_Z,
                box.weight / W_MAX, vol / TRUCK_VOL,
            ]

        cand_feats = np.zeros((MAX_CANDS, 7), dtype=np.float32)
        action_mask = np.zeros(MAX_CANDS, dtype=bool)

        for i, cv in enumerate(self._candidates):
            if cv.cand is not None:
                x0, y0, z0, x1, y1, z1 = cv.cand.aabb
                dx, dy, dz = cv.cand.world_dims
                cand_feats[i] = [
                    (x0 + x1) / 2 / TRUCK_X,
                    (y0 + y1) / 2 / TRUCK_Y,
                    (z0 + z1) / 2 / TRUCK_Z,
                    dx / TRUCK_X, dy / TRUCK_Y, dz / TRUCK_Z,
                    ORIENTATIONS.index(cv.cand.orientation) / 5.0,
                ]
                action_mask[i] = cv.valid

        n_rem = len(self._queue)
        scalars = np.array([
            float(self._state.density),
            self._state.max_x_reached / TRUCK_X,
            n_rem / max(self.cfg.seq_len, 1),
        ], dtype=np.float32)

        return {
            "bin_matrix": bin_matrix,
            "item_features": item_feats,
            "candidate_features": cand_feats,
            "action_mask": action_mask,
            "scalars": scalars,
        }


# --------------- small helpers ---------------

class _CV:
    """Candidate + validity flag."""
    __slots__ = ("cand", "valid")

    def __init__(self, cand: Candidate | None, valid: bool) -> None:
        self.cand = cand
        self.valid = valid


def _min_weight_in_footprint(
    state: SimState,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z_base: float,
    placed_weights: list[float],
    tol: float = 0.02,
) -> float | None:
    """Return the minimum weight among boxes whose top is at z_base and overlaps (x0,y0,x1,y1).

    Returns None if no supporting boxes found (box rests on floor).
    """
    if z_base < tol:
        return None
    min_w: float | None = None
    for pb, wt in zip(state.placed_boxes, placed_weights):
        bx0, by0, bz0, bx1, by1, bz1 = pb.aabb()
        if abs(bz1 - z_base) > tol:
            continue
        if bx1 <= x0 + tol or bx0 >= x1 - tol:
            continue
        if by1 <= y0 + tol or by0 >= y1 - tol:
            continue
        if min_w is None or wt < min_w:
            min_w = wt
    return min_w


def _min_weight_in_footprint_cached(
    placed_aabbs: list[tuple[float, float, float, float, float, float]],
    placed_weights: list[float],
    x0: float, y0: float, x1: float, y1: float,
    z_base: float, tol: float = 0.02,
) -> float | None:
    """Same as _min_weight_in_footprint but takes precomputed AABBs.

    Caller is responsible for passing the AABBs in the same order as weights.
    Avoids recomputing pb.aabb() per (candidate × placed_box) pair.
    """
    if z_base < tol:
        return None
    min_w: float | None = None
    for (bx0, by0, bz0, bx1, by1, bz1), wt in zip(placed_aabbs, placed_weights):
        if abs(bz1 - z_base) > tol:
            continue
        if bx1 <= x0 + tol or bx0 >= x1 - tol:
            continue
        if by1 <= y0 + tol or by0 >= y1 - tol:
            continue
        if min_w is None or wt < min_w:
            min_w = wt
    return min_w
