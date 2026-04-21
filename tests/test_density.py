"""Unit tests for the density formula."""
from __future__ import annotations

from src.sim.density import density
from src.sim.heightmap import TRUCK_HEIGHT, TRUCK_WIDTH


def test_empty_truck_density_is_zero():
    assert density(0.0, 0.0, TRUCK_WIDTH, TRUCK_HEIGHT) == 0.0
    assert density(0.0, 1.0, TRUCK_WIDTH, TRUCK_HEIGHT) == 0.0


def test_full_slab_density_is_one():
    # One slab spanning the full cross section at x = max_x.
    max_x = 1.0
    vol = max_x * TRUCK_WIDTH * TRUCK_HEIGHT
    assert density(vol, max_x, TRUCK_WIDTH, TRUCK_HEIGHT) == 1.0


def test_density_penalises_deep_single_box():
    # One 1×1×1 m³ box placed at the very back of the truck. max_x = 2.0 m.
    d = density(1.0, 2.0, TRUCK_WIDTH, TRUCK_HEIGHT)
    # denom = 2.0 * 2.6 * 2.75 = 14.3 → d ≈ 0.0699
    assert 0.06 < d < 0.08


def test_density_same_volume_better_if_max_x_smaller():
    vol = 2.0  # m³
    d_tight = density(vol, 0.5, TRUCK_WIDTH, TRUCK_HEIGHT)
    d_spread = density(vol, 1.5, TRUCK_WIDTH, TRUCK_HEIGHT)
    assert d_tight > d_spread
