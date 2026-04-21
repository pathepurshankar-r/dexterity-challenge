"""Reward formulations — Phase 6d A/B harness.

Two formulations. Phase 7 picks the winner on learning speed:

1. ``density_delta`` — straight ``r_t = Δdensity``. Since density has
   ``max_x_reached`` in the denominator, an implicit ``max_x`` penalty is
   already baked in. If a placement extends the pack front by more than
   the volume it adds, ``Δdensity`` is negative.

2. ``density_delta_with_maxx_shaping`` — ``r_t = Δdensity + λ · I[Δmax_x < ε]``.
   A *bonus* (not penalty) when the placement didn't advance the front.
   Encourages the policy to fill behind the front before extending it —
   useful if density_delta turns out to be too sparse.

Terminal bonus and unstable-termination penalty are shared between both.
Keep ``terminal_bonus_coef`` modest (default 1.0) so the terminal signal
doesn't dominate the step rewards — reward balance is itself a Phase 7
knob.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.sim.density import density as dexterity_density
from src.sim.simulator import SimState


@dataclass
class RewardConfig:
    formulation: str = "density_delta"  # or "density_delta_with_maxx_shaping"
    lam_maxx_bonus: float = 0.001  # small — comparable to typical Δdensity
    max_x_bonus_threshold_m: float = 1e-4  # Δmax_x below this counts as "no advance"
    unstable_penalty: float = -2.0
    terminal_bonus_coef: float = 1.0
    invalid_action_penalty: float = -10.0


def compute_step_reward(
    state_before: SimState,
    state_after: SimState,
    cfg: RewardConfig,
) -> float:
    """Per-step reward after a successful placement."""
    d_before = _density(state_before)
    d_after = _density(state_after)
    r = d_after - d_before
    if cfg.formulation == "density_delta_with_maxx_shaping":
        dmx = state_after.max_x_reached - state_before.max_x_reached
        if dmx < cfg.max_x_bonus_threshold_m:
            r += cfg.lam_maxx_bonus
    return float(r)


def compute_terminal_reward(final_state: SimState, cfg: RewardConfig) -> float:
    """End-of-episode bonus proportional to final density."""
    return cfg.terminal_bonus_coef * _density(final_state)


def unstable_penalty(cfg: RewardConfig) -> float:
    return cfg.unstable_penalty


def invalid_action_penalty(cfg: RewardConfig) -> float:
    return cfg.invalid_action_penalty


def _density(state: SimState) -> float:
    hm = state.heightmap
    return dexterity_density(
        state.sum_volume, state.max_x_reached, hm.width_m, hm.height_m
    )
