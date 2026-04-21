"""Unit tests for the naive floor-packing geometry helper."""
from __future__ import annotations

from src.heuristic.naive import naive_floor_position
from src.sim.heightmap import TRUCK_DEPTH, TRUCK_WIDTH


def test_first_box_placed_at_row_start():
    pos, cur = naive_floor_position([1.0, 1.0, 1.0], (0.0, 0.0, 0.0))
    assert pos == [0.5, 0.5, 0.5]
    assert cur == (0.0, 1.0, 1.0)


def test_wraps_to_new_row_when_width_exceeded():
    # Row already has 2.4m of Y used; next box of width 0.5 would exceed 2.6m,
    # so the agent starts a new row at x = previous row_max_length (1.0), y = 0.
    pos, cur = naive_floor_position([0.8, 0.5, 0.3], (0.0, 2.4, 1.0))
    assert pos == [1.4, 0.25, 0.15]
    assert cur == (1.0, 0.5, 0.8)


def test_returns_none_when_depth_exhausted():
    # Start a new row but x already equals truck depth.
    pos, cur_out = naive_floor_position([0.1, 0.1, 0.1], (TRUCK_DEPTH, 0.0, 0.0))
    assert pos is None
    assert cur_out == (TRUCK_DEPTH, 0.0, 0.0)


def test_truck_constants_match_spec():
    assert TRUCK_DEPTH == 2.0
    assert TRUCK_WIDTH == 2.6
