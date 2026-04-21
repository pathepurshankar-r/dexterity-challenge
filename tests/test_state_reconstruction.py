"""Regression tests for _state_from_placed_boxes — especially the
compete-mode settling slop that caused Phase 5's first-pass catastrophe."""
from __future__ import annotations

from src.run.play_heuristic import _state_from_placed_boxes

IDENTITY = [1.0, 0.0, 0.0, 0.0]


def test_reconstructs_exact_dev_mode_placement():
    pb = [{
        "id": "b1",
        "dimensions": [0.5, 0.5, 0.5],
        "position": [0.25, 0.25, 0.25],
        "orientation_wxyz": IDENTITY,
    }]
    state = _state_from_placed_boxes(pb)
    assert len(state.placed_boxes) == 1
    assert state.max_x_reached == 0.5


def test_clamps_3mm_below_floor_settling():
    """Exact case from Phase-5 game g_aaa4de32d007 box 1:
    physics settled a 0.233-tall box with centre at z=0.11365 ⇒ z0=-0.00285."""
    pb = [{
        "id": "settled",
        "dimensions": [0.271, 0.414, 0.233],
        "position": [0.139, 0.210, 0.11365],  # z0 = -0.00285 before clamp
        "orientation_wxyz": IDENTITY,
    }]
    state = _state_from_placed_boxes(pb)
    assert len(state.placed_boxes) == 1, "physics slop should not skip the box"


def test_clamps_box_embedded_in_wall():
    """If physics jitters x slightly negative, the reconstruction clamps
    rather than dropping the box."""
    pb = [{
        "id": "settled",
        "dimensions": [0.5, 0.5, 0.5],
        "position": [0.2499, 0.25, 0.25],  # x0 = -0.0001
        "orientation_wxyz": IDENTITY,
    }]
    state = _state_from_placed_boxes(pb)
    assert len(state.placed_boxes) == 1


def test_skips_box_with_broken_orientation():
    pb = [{
        "id": "zero-quat",
        "dimensions": [0.5, 0.5, 0.5],
        "position": [0.25, 0.25, 0.25],
        "orientation_wxyz": [0.0, 0.0, 0.0, 0.0],  # degenerate
    }]
    state = _state_from_placed_boxes(pb)
    assert state.placed_boxes == []


def test_tolerates_compete_mode_rotational_jitter():
    """Exact case from Phase-5 game g_a1d4c5409980 box 1: physics added 0.3°
    of rotation to a settled box (quat = [0.99998, -0.003, 0.005, -0.002]).
    The previous orientation matcher used componentwise atol=1e-3 which
    rejected this; the current one uses rotation-angle and snaps to nearest.
    """
    pb = [{
        "id": "settled",
        "dimensions": [0.262, 0.629, 0.198],
        "position": [0.134, 0.317, 0.0960],
        "orientation_wxyz": [0.99998, -0.003, 0.005, -0.002],
    }]
    state = _state_from_placed_boxes(pb)
    assert len(state.placed_boxes) == 1, (
        "box must be replayed despite sub-degree rotational jitter"
    )


def test_snaps_heavily_rotated_box_rather_than_dropping():
    """A box that tumbled 45° mid-game must still be represented in the sim —
    even an approximate axis-aligned AABB is better than a ghost box that lets
    the agent plan right on top of it."""
    import math
    # 45° about z
    q = [math.cos(math.pi / 8), 0.0, 0.0, math.sin(math.pi / 8)]
    pb = [{
        "id": "tumbled",
        "dimensions": [0.4, 0.3, 0.2],
        "position": [0.5, 0.5, 0.15],
        "orientation_wxyz": q,
    }]
    state = _state_from_placed_boxes(pb)
    assert len(state.placed_boxes) == 1


def test_replays_multiple_boxes_with_slop():
    """Two boxes touching at y=0.43 (the same pattern that broke Phase 2),
    both with sub-mm physics slop — both should be replayed."""
    pb = [
        {"id": "a", "dimensions": [0.2, 0.43, 0.2],
         "position": [0.1000, 0.2150, 0.09995],   # z0 = -5e-5
         "orientation_wxyz": IDENTITY},
        {"id": "b", "dimensions": [0.2, 0.32, 0.2],
         "position": [0.1000, 0.5900, 0.10005],
         "orientation_wxyz": IDENTITY},
    ]
    state = _state_from_placed_boxes(pb)
    assert len(state.placed_boxes) == 2
