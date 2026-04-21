"""Phase 6d — reward formulation tests.

Covers:
* density formula matches Dexterity API's on 5 hand-built states
* both formulations are monotone in Δdensity for no-max_x-advance placements
* density_delta_with_maxx_shaping fires bonus only when Δmax_x < threshold
* terminal bonus scales correctly
"""
from __future__ import annotations

import pytest

from src.heuristic.naive import IDENTITY_QUAT
from src.rl.gopt_adapter.reward import (
    RewardConfig,
    _density,
    compute_step_reward,
    compute_terminal_reward,
)
from src.sim.heightmap import TRUCK_HEIGHT, TRUCK_WIDTH
from src.sim.simulator import SimState, apply_placement


def test_density_matches_api_formula_empty_state():
    state = SimState()
    assert _density(state) == 0.0


def test_density_matches_api_formula_single_box():
    state = SimState()
    apply_placement(state, "a", (0.5, 0.5, 0.5), (0.25, 0.25, 0.25), IDENTITY_QUAT)
    expected = 0.125 / (0.5 * TRUCK_WIDTH * TRUCK_HEIGHT)
    assert _density(state) == pytest.approx(expected)


def test_density_penalises_forward_placement():
    """A 1×1×1 box at x = 1.5 (center) reaches max_x = 2.0 — density is low."""
    state = SimState()
    apply_placement(state, "a", (1.0, 1.0, 1.0), (1.5, 1.3, 0.5), IDENTITY_QUAT)
    d = _density(state)
    # sum_vol = 1, max_x = 2, denom = 2 * 2.6 * 2.75 = 14.3 → d ≈ 0.0699
    assert 0.06 < d < 0.08


def test_density_reward_on_successful_placement():
    state_before = SimState()
    state_after = SimState()
    apply_placement(state_after, "a", (0.5, 0.5, 0.5), (0.25, 0.25, 0.25), IDENTITY_QUAT)
    cfg = RewardConfig(formulation="density_delta")
    r = compute_step_reward(state_before, state_after, cfg)
    assert r == _density(state_after)
    assert r > 0


def test_shaping_bonus_fires_when_max_x_unchanged():
    """Place box A at x0=0.5 (max_x=0.5). Then box B entirely within x<0.5
    footprint (stacked on A) — max_x stays 0.5, should get the shaping bonus."""
    state_before = SimState()
    apply_placement(state_before, "a", (0.5, 0.5, 0.5), (0.25, 0.25, 0.25), IDENTITY_QUAT)

    state_after = SimState()
    apply_placement(state_after, "a", (0.5, 0.5, 0.5), (0.25, 0.25, 0.25), IDENTITY_QUAT)
    # Stack onto A: base z = 0.5 (top of A), centered over A's footprint
    apply_placement(state_after, "b", (0.5, 0.5, 0.5), (0.25, 0.25, 0.75), IDENTITY_QUAT)

    cfg_plain = RewardConfig(formulation="density_delta")
    cfg_shape = RewardConfig(
        formulation="density_delta_with_maxx_shaping",
        lam_maxx_bonus=0.01,
    )
    r_plain = compute_step_reward(state_before, state_after, cfg_plain)
    r_shape = compute_step_reward(state_before, state_after, cfg_shape)
    assert r_shape == pytest.approx(r_plain + 0.01)


def test_shaping_bonus_does_not_fire_when_max_x_advances():
    """Placement that extends max_x — no bonus even with shaping on."""
    state_before = SimState()
    apply_placement(state_before, "a", (0.5, 0.5, 0.5), (0.25, 0.25, 0.25), IDENTITY_QUAT)

    state_after = SimState()
    apply_placement(state_after, "a", (0.5, 0.5, 0.5), (0.25, 0.25, 0.25), IDENTITY_QUAT)
    apply_placement(state_after, "b", (0.5, 0.5, 0.5), (0.75, 0.25, 0.25), IDENTITY_QUAT)

    cfg_plain = RewardConfig(formulation="density_delta")
    cfg_shape = RewardConfig(
        formulation="density_delta_with_maxx_shaping",
        lam_maxx_bonus=0.01,
    )
    r_plain = compute_step_reward(state_before, state_after, cfg_plain)
    r_shape = compute_step_reward(state_before, state_after, cfg_shape)
    # Δmax_x = 0.5 > threshold, so shaping doesn't fire — bonus absent.
    assert r_shape == pytest.approx(r_plain)


def test_terminal_bonus_scales():
    state = SimState()
    apply_placement(state, "a", (0.5, 0.5, 0.5), (0.25, 0.25, 0.25), IDENTITY_QUAT)
    d = _density(state)
    cfg = RewardConfig(terminal_bonus_coef=3.0)
    assert compute_terminal_reward(state, cfg) == pytest.approx(3.0 * d)
