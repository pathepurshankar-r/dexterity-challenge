"""Unit tests for the 2-D heightmap."""
from __future__ import annotations

import numpy as np

from src.sim.heightmap import TRUCK_DEPTH, TRUCK_WIDTH, Heightmap


def test_default_grid_shape_matches_truck():
    hm = Heightmap()
    assert hm.nx == 100  # 2.0m / 0.02m
    assert hm.ny == 130  # 2.6m / 0.02m
    assert hm.grid.shape == (100, 130)
    assert hm.grid.sum() == 0.0


def test_place_updates_cells_and_top_in_rect():
    hm = Heightmap()
    hm.place(0.0, 0.0, 1.0, 1.0, z_top=0.5)
    assert hm.top_in_rect(0.0, 0.0, 1.0, 1.0) == 0.5
    # Uncovered region still at 0
    assert hm.top_in_rect(1.0, 1.0, 2.0, 2.0) == 0.0


def test_successive_placements_compose():
    hm = Heightmap()
    hm.place(0.0, 0.0, 0.5, 0.5, z_top=0.3)  # box A on floor
    hm.place(0.0, 0.0, 0.5, 0.5, z_top=0.9)  # box B stacked
    assert hm.top_in_rect(0.0, 0.0, 0.5, 0.5) == 0.9


def test_support_fraction_full_support():
    hm = Heightmap()
    hm.place(0.0, 0.0, 0.5, 0.5, z_top=0.3)
    # Next box sits flush on top of A over the same footprint.
    frac = hm.support_fraction(0.0, 0.0, 0.5, 0.5, z_base=0.3)
    assert frac == 1.0


def test_support_fraction_half_support():
    hm = Heightmap()
    # Half the footprint is at z=0.3, the other half is the floor (z=0).
    hm.place(0.0, 0.0, 0.5, 0.5, z_top=0.3)
    # New box is 1m wide, spanning [0, 1] — left half on top of A, right half
    # on the floor. Base at 0.3 → right-half cells are 0.3 away from base → not
    # supporting. Support fraction ≈ 0.5.
    frac = hm.support_fraction(0.0, 0.0, 1.0, 0.5, z_base=0.3)
    assert 0.48 <= frac <= 0.52


def test_support_mask_shape():
    hm = Heightmap()
    mask = hm.support_mask(0.0, 0.0, 0.2, 0.4, z_base=0.0)
    assert mask.shape == (10, 20)  # 0.2m / 0.02m × 0.4m / 0.02m
    assert mask.all()  # floor is all at z=0, so all supporting


def test_place_out_of_bounds_is_clipped():
    hm = Heightmap()
    hm.place(-1.0, -1.0, 0.1, 0.1, z_top=1.0)
    # Only the in-bounds portion got written
    assert hm.grid[0:5, 0:5].min() == 1.0
    assert hm.grid[5:, 5:].max() == 0.0


def test_copy_is_independent():
    hm = Heightmap()
    hm.place(0.0, 0.0, 0.1, 0.1, z_top=0.5)
    hm2 = hm.copy()
    hm2.place(0.0, 0.0, 0.1, 0.1, z_top=1.0)
    assert hm.top_in_rect(0.0, 0.0, 0.1, 0.1) == 0.5
    assert hm2.top_in_rect(0.0, 0.0, 0.1, 0.1) == 1.0
