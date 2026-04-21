"""Phase 6e — is_stable_strict tests + stochastic settle tests."""
from __future__ import annotations

import numpy as np

from src.heuristic.naive import IDENTITY_QUAT
from src.sim.heightmap import Heightmap
from src.sim.simulator import SimState, apply_placement
from src.sim.stability import is_stable_strict


def _hm_with_floor_box(dims, center):
    hm = Heightmap()
    # Place a box on the floor via direct heightmap update.
    L, W, H = dims
    cx, cy, cz = center
    hm.place(cx - L / 2, cy - W / 2, cx + L / 2, cy + W / 2, z_top=H)
    return hm


def test_strict_floor_placement_is_stable():
    hm = Heightmap()
    ok, reason = is_stable_strict(hm, 0.0, 0.0, 0.5, 0.5, z_base=0.0)
    assert ok
    assert reason == "floor"


def test_strict_full_coverage_is_stable():
    hm = _hm_with_floor_box((0.5, 0.5, 0.3), (0.25, 0.25, 0.15))
    # Stack identical footprint on top.
    ok, reason = is_stable_strict(hm, 0.0, 0.0, 0.5, 0.5, z_base=0.3)
    assert ok, reason


def test_strict_rejects_low_support():
    hm = _hm_with_floor_box((0.3, 0.3, 0.3), (0.15, 0.15, 0.15))
    # Put a big box centered over tiny pillar — support fraction too low.
    ok, reason = is_stable_strict(hm, 0.0, 0.0, 1.0, 1.0, z_base=0.3)
    assert not ok
    assert reason == "insufficient_support"


def test_strict_rejects_overhang():
    """Support ~100 % of the contact cells, but the supporting area doesn't
    reach the box's right edge — overhang > 20 %."""
    hm = _hm_with_floor_box((1.0, 0.3, 0.3), (0.5, 0.15, 0.15))  # floor box up to x=1.0
    # New box extends x=[0, 1.8]. 1.0m supported, 0.8m overhang. 0.8/1.8 ≈ 44 % overhang.
    ok, reason = is_stable_strict(hm, 0.0, 0.0, 1.8, 0.3, z_base=0.3)
    assert not ok
    assert reason in ("insufficient_support", "com_outside_hull", "overhang_x")


def test_strict_overhang_threshold_tightens():
    """With overhang_max=0.05 (much stricter), a 10 % overhang is rejected."""
    hm = _hm_with_floor_box((1.0, 0.3, 0.3), (0.5, 0.15, 0.15))
    ok_loose, _ = is_stable_strict(hm, 0.0, 0.0, 1.1, 0.3, z_base=0.3, overhang_max=0.25)
    ok_strict, reason = is_stable_strict(hm, 0.0, 0.0, 1.1, 0.3, z_base=0.3, overhang_max=0.05)
    # Loose may or may not pass (depends on COM). Strict with 0.05 must reject.
    assert not ok_strict
    assert reason in ("insufficient_support", "com_outside_hull", "overhang_x")


def test_settle_noise_perturbs_placement():
    """With settle_noise_sigma set, the placed box's world centre is jittered."""
    rng = np.random.default_rng(7)
    state = SimState()
    sigma = (0.01, 0.01, 0.01)  # 1 cm per axis
    placed = apply_placement(
        state, "a", (0.4, 0.4, 0.4), (0.5, 0.5, 0.5), IDENTITY_QUAT,
        settle_noise_sigma=sigma, rng=rng,
    )
    # Expect deviation > 0 in general (not exact due to RNG, but very likely > 1 μm).
    dx = placed.position[0] - 0.5
    dy = placed.position[1] - 0.5
    dz = placed.position[2] - 0.5
    assert abs(dx) > 1e-6
    assert abs(dy) > 1e-6
    assert abs(dz) > 1e-6


def test_settle_noise_default_exact():
    """Without settle_noise_sigma, placement is bit-exact (backward compat)."""
    state = SimState()
    placed = apply_placement(
        state, "a", (0.4, 0.4, 0.4), (0.5, 0.5, 0.5), IDENTITY_QUAT,
    )
    assert placed.position == (0.5, 0.5, 0.5)
