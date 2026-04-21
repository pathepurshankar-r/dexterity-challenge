"""Unit tests for the local simulator."""
from __future__ import annotations

import math

import pytest

from src.geometry.orientations import ORIENTATIONS
from src.sim.heightmap import TRUCK_HEIGHT, TRUCK_WIDTH
from src.sim.simulator import (
    PlacementError,
    SimState,
    apply_placement,
    orientation_from_quat,
    run_episode,
)

IDENTITY = [1.0, 0.0, 0.0, 0.0]


def test_orientation_from_quat_identifies_each():
    for o in ORIENTATIONS:
        matched = orientation_from_quat(o.quaternion)
        assert matched is not None and matched.perm == o.perm


def test_orientation_from_quat_handles_negated_quaternion():
    q = ORIENTATIONS[1].quaternion
    negated = tuple(-v for v in q)
    matched = orientation_from_quat(negated)
    assert matched is not None and matched.perm == ORIENTATIONS[1].perm


def test_orientation_from_quat_rejects_arbitrary():
    # 45° rotation about (1,1,0) — not axis-aligned
    q = (math.cos(math.pi / 8), math.sin(math.pi / 8) / math.sqrt(2),
         math.sin(math.pi / 8) / math.sqrt(2), 0.0)
    assert orientation_from_quat(q) is None


def test_single_box_placement_updates_state():
    state = SimState()
    apply_placement(state, "b1", (1.0, 1.0, 1.0), (0.5, 0.5, 0.5), IDENTITY)
    assert len(state.placed_boxes) == 1
    assert state.max_x_reached == 1.0
    assert state.sum_volume == 1.0
    assert state.density == 1.0 / (1.0 * TRUCK_WIDTH * TRUCK_HEIGHT)


def test_placement_out_of_bounds_raises():
    state = SimState()
    with pytest.raises(PlacementError):
        apply_placement(state, "b1", (1.0, 1.0, 1.0), (2.0, 0.5, 0.5), IDENTITY)  # x extends to 2.5


def test_overlap_raises():
    state = SimState()
    apply_placement(state, "b1", (1.0, 1.0, 1.0), (0.5, 0.5, 0.5), IDENTITY)
    # Second box at the same footprint with base z below top → overlap
    with pytest.raises(PlacementError):
        apply_placement(state, "b2", (0.5, 0.5, 0.5), (0.25, 0.25, 0.25), IDENTITY)


def test_stacking_onto_previous_box_is_allowed():
    state = SimState()
    apply_placement(state, "b1", (1.0, 1.0, 1.0), (0.5, 0.5, 0.5), IDENTITY)  # top z=1.0
    apply_placement(state, "b2", (1.0, 1.0, 1.0), (0.5, 0.5, 1.5), IDENTITY)  # sits on top
    assert state.max_x_reached == 1.0
    assert state.sum_volume == 2.0


def test_enforce_stability_rejects_cantilever():
    state = SimState()
    apply_placement(state, "b1", (0.5, 0.5, 0.3), (0.25, 0.25, 0.15), IDENTITY)
    # Second box has COM at x=1.0, support only on left 0.5 of its footprint.
    with pytest.raises(PlacementError):
        apply_placement(
            state,
            "b2",
            (2.0, 0.5, 0.1),
            (1.0, 0.25, 0.35),
            IDENTITY,
            enforce_stability=True,
        )


def test_run_episode_terminates_on_policy_stop():
    seq = [{"id": f"b{i}", "dimensions": [0.5, 0.5, 0.5], "weight": 1.0} for i in range(10)]

    def policy(cur, nxt, state):
        if len(state.placed_boxes) >= 3:
            return None  # /stop
        n = len(state.placed_boxes)
        return ([0.25 + 0.5 * n, 0.25, 0.25], IDENTITY)

    state, reason = run_episode(seq, policy)
    assert reason == "player_stop"
    assert len(state.placed_boxes) == 3


def test_run_episode_reports_unstable_under_enforcement():
    seq = [
        {"id": "b1", "dimensions": [0.5, 0.5, 0.3], "weight": 1.0},
        {"id": "b2", "dimensions": [2.0, 0.5, 0.1], "weight": 1.0},
    ]

    def policy(cur, nxt, state):
        if cur["id"] == "b1":
            return ([0.25, 0.25, 0.15], IDENTITY)
        return ([1.0, 0.25, 0.35], IDENTITY)  # cantilever

    state, reason = run_episode(seq, policy, enforce_stability=True)
    assert reason == "unstable"
    assert len(state.placed_boxes) == 1


def test_run_episode_completes_small_sequence():
    seq = [
        {"id": "b1", "dimensions": [0.5, 0.5, 0.5], "weight": 1.0},
        {"id": "b2", "dimensions": [0.5, 0.5, 0.5], "weight": 1.0},
    ]

    def policy(cur, nxt, state):
        n = len(state.placed_boxes)
        return ([0.25 + 0.5 * n, 0.25, 0.25], IDENTITY)

    state, reason = run_episode(seq, policy)
    assert reason == "completed"
    assert state.sum_volume == 0.25  # 2 × 0.125


def test_rotated_box_dims_reflected_in_state():
    state = SimState()
    # Use orientation 2 (perm (0,2,1)) — world dims become (dim0, dim2, dim1).
    quat = list(ORIENTATIONS[2].quaternion)
    # body dims = (0.4, 0.6, 0.8) → world dims (0.4, 0.8, 0.6)
    apply_placement(state, "b1", (0.4, 0.6, 0.8), (0.2, 0.4, 0.3), quat)
    placed = state.placed_boxes[0]
    assert placed.world_dims == pytest.approx((0.4, 0.8, 0.6))
    assert state.max_x_reached == pytest.approx(0.4)
