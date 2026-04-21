"""Unit tests for the approximate stability check."""
from __future__ import annotations

from src.sim.heightmap import Heightmap
from src.sim.stability import _convex_hull_2d, _point_in_convex_polygon, is_stable


def test_box_on_floor_is_stable():
    hm = Heightmap()
    assert is_stable(hm, 0.0, 0.0, 0.5, 0.5, z_base=0.0) is True


def test_box_fully_supported_on_top_of_prior_placement():
    hm = Heightmap()
    hm.place(0.0, 0.0, 0.5, 0.5, z_top=0.3)
    # Same footprint on top.
    assert is_stable(hm, 0.0, 0.0, 0.5, 0.5, z_base=0.3) is True


def test_cantilever_unsupported_is_unstable():
    hm = Heightmap()
    # Place a small box at the origin; its top is at z=0.3 in [0, 0.5]².
    hm.place(0.0, 0.0, 0.5, 0.5, z_top=0.3)
    # Now place a much longer box whose COM hangs off the right edge: footprint
    # [0, 2.0] × [0, 0.5], supported only on [0, 0.5]². COM_x = 1.0, support
    # AABB is x ∈ [0, 0.5], so COM is outside.
    assert is_stable(hm, 0.0, 0.0, 2.0, 0.5, z_base=0.3) is False


def test_box_with_no_supporting_cells_is_unstable():
    hm = Heightmap()
    # Floor is at z=0 everywhere; requesting z_base=0.5 finds no supporting cells.
    assert is_stable(hm, 0.0, 0.0, 0.5, 0.5, z_base=0.5) is False


def test_convex_hull_basic_square():
    pts = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.5, 0.5)]
    hull = _convex_hull_2d(pts)
    assert set(hull) == {(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)}


def test_point_in_polygon_inside_and_outside():
    hull = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    assert _point_in_convex_polygon(hull, 0.5, 0.5) is True
    assert _point_in_convex_polygon(hull, 1.5, 0.5) is False
    # boundary inclusive
    assert _point_in_convex_polygon(hull, 0.0, 0.5) is True


def test_balanced_on_two_pillars_fails_conservatively():
    """COM hangs between two supporting corners — convex hull includes it."""
    hm = Heightmap()
    hm.place(0.0, 0.0, 0.1, 0.1, z_top=0.3)
    hm.place(0.9, 0.0, 1.0, 0.1, z_top=0.3)
    # Lid box spans [0, 1.0] × [0, 0.1]. COM_x = 0.5, which lies between two
    # support patches; AABB hull covers it → stable by our approximation.
    assert is_stable(hm, 0.0, 0.0, 1.0, 0.1, z_base=0.3) is True
