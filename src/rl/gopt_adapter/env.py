"""Gymnasium env wrapping our SimState + EP candidate generator.

Observation shapes chosen to be compatible with GOPT's Packing
Transformer in Phase 6f / 7 — EMS list ``(k, 6)``, heightmap
``(1, L, W)``, per-orientation current-box dims ``(n_ori, 3)``, and a
pairwise action mask. All coordinates normalised to [0, 1] so the
policy doesn't see truck-dimension magic numbers.

Phase 6c uses ``n_ori = 2`` (``GOPT_ORIENTATIONS_2``) to stay aligned
with GOPT's native action space. Phase 6f extends to ``n_ori = 6``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.geometry.extreme_points import (
    Candidate,
    derive_eps_from_state,
    generate_candidates,
)
from src.rl.gopt_adapter.box_sampler import EmpiricalBoxSampler
from src.rl.gopt_adapter.orientations import GOPT_ORIENTATIONS_2, GOPT_ORIENTATIONS_6
from src.rl.gopt_adapter.reward import (
    RewardConfig,
    compute_step_reward,
    compute_terminal_reward,
    invalid_action_penalty as _invalid_penalty,
)
from src.sim.heightmap import TRUCK_DEPTH, TRUCK_HEIGHT, TRUCK_WIDTH
from src.sim.simulator import PlacementError, SimState, apply_placement
from src.sim.stability import is_stable_strict

K_PLACEMENT = 80  # GOPT default candidate count per step


@dataclass
class _SnapshotForReward:
    """Minimal before-placement view used by compute_step_reward. We don't
    need to deep-copy the heightmap; reward is a function of sum_volume
    and max_x_reached, both of which are scalars captured at snapshot time."""
    max_x_reached: float
    sum_volume: float
    heightmap: Any  # duck-typed — reward reads heightmap.width_m / .height_m


@dataclass
class EnvConfig:
    k_placement: int = K_PLACEMENT
    sequence_length: int = 120
    truck_depth: float = TRUCK_DEPTH
    truck_width: float = TRUCK_WIDTH
    truck_height: float = TRUCK_HEIGHT
    heightmap_nx: int = 100
    heightmap_ny: int = 130
    invalid_action_penalty: float = -10.0
    # Phase 6e's is_stable_strict is applied at the action-mask level when
    # ``mask_enforces_stability`` is True. Disabled by default so
    # pre-existing behavior / tests keep working; new training runs
    # (post-sim-to-real-gap investigation, 2026-04-22) enable it via
    # configs/rl_cluster.yaml so the policy never sees unstable (ems,
    # ori) pairs as valid actions. Thresholds default to a loose 0.85 /
    # 0.15 at training time — looser than the 0.95 / 0.10 runtime filter
    # in api_bridge.py — so the policy has enough action-space breadth
    # to explore while still being prevented from picking the worst
    # cascade-prone placements.
    mask_enforces_stability: bool = False
    mask_support_min: float = 0.85
    mask_overhang_max: float = 0.15


class DexterityPackingEnv(gym.Env):
    """Online 3D bin-packing env over our heightmap sim."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        sampler: EmpiricalBoxSampler,
        config: EnvConfig | None = None,
        reward_config: RewardConfig | None = None,
        use_6_orientations: bool = False,
    ):
        self.sampler = sampler
        self.config = config or EnvConfig()
        self.reward_config = reward_config or RewardConfig()
        self.orientations = (
            GOPT_ORIENTATIONS_6 if use_6_orientations else GOPT_ORIENTATIONS_2
        )
        self.n_ori = len(self.orientations)
        self.action_space = spaces.Discrete(self.config.k_placement * self.n_ori)

        k = self.config.k_placement
        self.observation_space = spaces.Dict({
            # heightmap normalised to [0, 1]
            "heightmap": spaces.Box(
                low=0.0, high=1.0,
                shape=(1, self.config.heightmap_nx, self.config.heightmap_ny),
                dtype=np.float32,
            ),
            # 2 orientations of the current box, dims normalised to [0, 1]
            "current_box_dims": spaces.Box(
                low=0.0, high=1.0, shape=(self.n_ori, 3), dtype=np.float32,
            ),
            # GOPT-style EMS: (x1, y1, z1, x2, y2, H) normalised
            "ems_list": spaces.Box(
                low=0.0, high=1.0, shape=(k, 6), dtype=np.float32,
            ),
            # pairwise mask: True = valid (ems_idx, ori_idx) pair
            "action_mask": spaces.Box(
                low=0, high=1, shape=(k, self.n_ori), dtype=np.int8,
            ),
            "current_density": spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32),
            "max_x_normalized": spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32),
            "boxes_remaining_normalized": spaces.Box(
                low=0.0, high=1.0, shape=(1,), dtype=np.float32,
            ),
        })

        # Per-episode state
        self.state: SimState | None = None
        self.box_queue: list[dict] = []
        self.current_idx: int = 0
        self._last_candidates: list[Candidate] = []

    # ---- Gymnasium API ----

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.state = SimState()
        self.box_queue = self.sampler.sample_sequence(
            self.config.sequence_length, seed=seed,
        )
        self.current_idx = 0
        self._last_candidates = []
        return self._build_obs(), {}

    def step(self, action: int):
        assert self.state is not None
        reward = 0.0
        terminated = False
        truncated = False
        info: dict[str, Any] = {}

        if self.current_idx >= len(self.box_queue):
            # Shouldn't happen if the mask is honoured, but bail gracefully.
            terminated = True
            return self._build_obs(), 0.0, terminated, truncated, info

        ems_idx, ori_idx = self._decode_action(action)
        candidates = self._last_candidates
        mask = self._action_mask(candidates)

        if (
            ems_idx >= len(candidates)
            or not mask[ems_idx, ori_idx]
        ):
            # Invalid action — treat as early termination with penalty
            info["invalid_action"] = True
            reward = _invalid_penalty(self.reward_config)
            terminated = True
            return self._build_obs(), reward, terminated, truncated, info

        candidate = candidates[ems_idx]
        current_box = self.box_queue[self.current_idx]
        state_before = _SnapshotForReward(
            max_x_reached=self.state.max_x_reached,
            sum_volume=self.state.sum_volume,
            heightmap=self.state.heightmap,
        )
        try:
            apply_placement(
                self.state,
                current_box["id"],
                current_box["dimensions"],
                candidate.position,
                list(candidate.orientation.quaternion),
            )
        except PlacementError as e:
            info["placement_error"] = str(e)
            reward = _invalid_penalty(self.reward_config)
            terminated = True
            return self._build_obs(), reward, terminated, truncated, info

        reward = compute_step_reward(state_before, self.state, self.reward_config)  # type: ignore[arg-type]
        info["density"] = self.state.density
        info["max_x"] = self.state.max_x_reached
        info["placed"] = len(self.state.placed_boxes)

        self.current_idx += 1
        if self.current_idx >= len(self.box_queue):
            terminated = True
            reward += compute_terminal_reward(self.state, self.reward_config)
        else:
            # Re-generate candidates for next obs; if none exist we end here.
            # When the stability mask is enforced, we also bail if the
            # mask admits no valid (ems, ori) pair — otherwise PPO would
            # see an all-False mask on the next step and sample garbage.
            next_dims = self.box_queue[self.current_idx]["dimensions"]
            self._last_candidates = self._gen_and_cap(next_dims)
            if not self._last_candidates:
                terminated = True
            elif self.config.mask_enforces_stability:
                if not self._action_mask(self._last_candidates).any():
                    terminated = True

        return self._build_obs(), float(reward), terminated, truncated, info

    # ---- observation builders ----

    def _build_obs(self) -> dict[str, np.ndarray]:
        assert self.state is not None
        cfg = self.config
        hm = self.state.heightmap

        # Heightmap
        hm_norm = (hm.grid / cfg.truck_height).astype(np.float32)
        hm_obs = hm_norm.reshape(1, *hm.grid.shape)
        # Resize/pad to declared observation shape if necessary
        if hm_obs.shape != (1, cfg.heightmap_nx, cfg.heightmap_ny):
            padded = np.zeros((1, cfg.heightmap_nx, cfg.heightmap_ny), dtype=np.float32)
            h = min(hm_obs.shape[1], cfg.heightmap_nx)
            w = min(hm_obs.shape[2], cfg.heightmap_ny)
            padded[:, :h, :w] = hm_obs[:, :h, :w]
            hm_obs = padded

        # Current box across n_ori orientations, normalised by respective truck axes.
        if self.current_idx < len(self.box_queue):
            body = self.box_queue[self.current_idx]["dimensions"]
        else:
            body = [0.0, 0.0, 0.0]
        dims_mat = np.zeros((self.n_ori, 3), dtype=np.float32)
        for i, orient in enumerate(self.orientations):
            wdx, wdy, wdz = orient.rotated_dims(tuple(body))
            dims_mat[i, 0] = wdx / cfg.truck_depth
            dims_mat[i, 1] = wdy / cfg.truck_width
            dims_mat[i, 2] = wdz / cfg.truck_height

        # Generate candidates for this step and build EMS + mask.
        if self.current_idx < len(self.box_queue) and not self._last_candidates:
            self._last_candidates = self._gen_and_cap(body)
        candidates = self._last_candidates
        ems = self._ems_tensor(candidates)
        mask = self._action_mask(candidates)

        density = np.array([self.state.density], dtype=np.float32)
        max_x_norm = np.array(
            [self.state.max_x_reached / cfg.truck_depth], dtype=np.float32
        )
        remaining = max(0, len(self.box_queue) - self.current_idx)
        remaining_norm = np.array(
            [remaining / max(1, len(self.box_queue))], dtype=np.float32
        )

        return {
            "heightmap": hm_obs,
            "current_box_dims": dims_mat,
            "ems_list": ems,
            "action_mask": mask,
            "current_density": density,
            "max_x_normalized": max_x_norm,
            "boxes_remaining_normalized": remaining_norm,
        }

    def _ems_tensor(self, candidates: list[Candidate]) -> np.ndarray:
        """Pack up to k_placement candidates into a (k, 6) EMS tensor,
        normalised to [0, 1]. Padded with zeros if fewer candidates.
        The 6 columns follow GOPT's format (x1, y1, z1, x2, y2, H) —
        we use the world-frame AABB's min corner + right-face + height."""
        k = self.config.k_placement
        out = np.zeros((k, 6), dtype=np.float32)
        cfg = self.config
        for i, c in enumerate(candidates[:k]):
            x0, y0, z0, x1, y1, z1 = c.aabb
            out[i] = [
                x0 / cfg.truck_depth,
                y0 / cfg.truck_width,
                z0 / cfg.truck_height,
                x1 / cfg.truck_depth,
                y1 / cfg.truck_width,
                (z1 - z0) / cfg.truck_height,
            ]
        return out

    def _action_mask(self, candidates: list[Candidate]) -> np.ndarray:
        """True where (ems_idx, ori_idx) would pair validly.

        Geometric validity: the candidate at ``ems_idx`` was emitted by
        the EP generator and its orientation is the one at ``ori_idx``
        (or the fallback column 0 if the orientation isn't in our enum).

        Physical validity (when ``config.mask_enforces_stability``):
        also runs ``is_stable_strict`` and zeroes out any cell where the
        placement would fail the support / overhang / COM-in-hull check.
        This is what closes the sim-to-real gap identified 2026-04-22 —
        the prior policy trained with no stability signal and learned
        to pick marginal placements that cascade under real physics.
        """
        k = self.config.k_placement
        mask = np.zeros((k, self.n_ori), dtype=np.int8)
        # Each candidate already commits to one orientation; expose it in
        # the matching column and keep the other columns' validity derived
        # from whether *any* candidate matches that orientation at that EP.
        # This is the 2-ori sidestep; Phase 6f redesigns mask properly.
        for i, c in enumerate(candidates[:k]):
            for j, orient in enumerate(self.orientations):
                if c.orientation is orient:
                    mask[i, j] = 1
        # Fallback: if the candidate's orientation isn't in our 2-subset,
        # mark column 0 true so the agent can still select that EP via the
        # "identity" action. Phase 6f removes this kludge.
        for i, c in enumerate(candidates[:k]):
            if mask[i].sum() == 0:
                mask[i, 0] = 1

        if not self.config.mask_enforces_stability:
            return mask

        hm = self.state.heightmap if self.state is not None else None
        if hm is None:
            return mask
        for i, c in enumerate(candidates[:k]):
            x0, y0, z0, x1, y1, z1 = c.aabb
            ok, _ = is_stable_strict(
                hm, x0, y0, x1, y1, z0,
                support_min=self.config.mask_support_min,
                overhang_max=self.config.mask_overhang_max,
            )
            if not ok:
                mask[i, :] = 0
        return mask

    def action_masks(self) -> np.ndarray:
        """sb3-contrib ActionMasker convention — flat bool array of valid actions.
        Returned from the env so MaskablePPO can mask invalid actions in its
        categorical distribution."""
        if not self._last_candidates:
            return np.zeros(self.action_space.n, dtype=bool)
        mask_2d = self._action_mask(self._last_candidates)
        return mask_2d.flatten().astype(bool)

    def _decode_action(self, action: int) -> tuple[int, int]:
        ems_idx, ori_idx = divmod(int(action), self.n_ori)
        return ems_idx, ori_idx

    def _gen_and_cap(self, body_dims) -> list[Candidate]:
        """Generate EP candidates, DBLF-sort, cap to ``k_placement``."""
        cands = generate_candidates(self.state, body_dims)
        cands.sort(key=lambda c: (c.aabb[2], c.aabb[0], c.aabb[1]))
        return cands[: self.config.k_placement]
