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
