"""Reward formulations for the O4M-SP Dexterity adaptation.

Three arms controlled by configs/o4m_*.yaml:

  A  (paper-pure)         r = α₁·r_LR + α₂·r_HD
  B  (dexterity-adapted)  r = α₁·r_LR + α₂·r_HD  − λ·Δmax_x
  C  (density-direct)     r = β·r_HD − λ·Δmax_x + Δdensity

Definitions (matching paper Eq. 2-4)
--------------------------------------
r_LR  = Δloading_rate = Δ(sum_volume / truck_volume)
r_HD  = −Δ(H_max − H_second_max) normalised by truck height
        positive when the gap between tallest and second-tallest z-column shrinks
        (rewards levelling / penalises creating tall isolated peaks)
Δmax_x = new max_x_reached − old max_x_reached (Dexterity-specific; the API
         scores on max_x so sprawl in x directly hurts the final density score)
Δdensity = change in API density score (arm C only)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


TRUCK_VOLUME = 2.0 * 2.6 * 2.75  # m³
TRUCK_HEIGHT = 2.75  # m  — used for r_HD normalisation


@dataclass
class RewardConfig:
    arm: Literal["A", "B", "C"] = "B"
    alpha1: float = 1.0   # r_LR weight
    alpha2: float = 0.5   # r_HD weight
    lambda_maxx: float = 20.0  # Δmax_x penalty coefficient
    beta_hd: float = 0.5  # r_HD weight in arm C


def _height_diff(grid: "np.ndarray") -> float:
    """(H_max − H_second_max) across width slices, normalised by truck height."""
    col_heights = grid.max(axis=0)  # max z per column (x-slice)
    if col_heights.size < 2:
        return 0.0
    sorted_h = np.sort(col_heights)[::-1]
    return float(sorted_h[0] - sorted_h[1]) / TRUCK_HEIGHT


def compute_reward(
    cfg: RewardConfig,
    *,
    prev_sum_volume: float,
    curr_sum_volume: float,
    prev_max_x: float,
    curr_max_x: float,
    prev_grid: "np.ndarray",
    curr_grid: "np.ndarray",
    prev_density: float = 0.0,
    curr_density: float = 0.0,
) -> float:
    """Compute a single-step reward given before/after simulator state.

    prev_grid / curr_grid: heightmap.grid (2D float, z-values in metres).
    """
    delta_volume = curr_sum_volume - prev_sum_volume

    r_lr = delta_volume / TRUCK_VOLUME

    # r_HD positive when pack levels (diff shrinks)
    r_hd = _height_diff(prev_grid) - _height_diff(curr_grid)

    delta_max_x = curr_max_x - prev_max_x

    if cfg.arm == "A":
        return cfg.alpha1 * r_lr + cfg.alpha2 * r_hd
    if cfg.arm == "B":
        return cfg.alpha1 * r_lr + cfg.alpha2 * r_hd - cfg.lambda_maxx * delta_max_x
    if cfg.arm == "C":
        delta_density = curr_density - prev_density
        return cfg.beta_hd * r_hd - cfg.lambda_maxx * delta_max_x + delta_density
    raise ValueError(f"Unknown reward arm: {cfg.arm!r}")
