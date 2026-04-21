"""Unit tests for the Extreme-Points candidate generator."""
from __future__ import annotations

import pytest

from src.geometry.extreme_points import (
    derive_eps_from_state,
    generate_candidates,
    initial_eps,
    update_eps_for_new_box,
)
from src.geometry.orientations import ORIENTATIONS
from src.sim.simulator import SimState, apply_placement

IDENTITY = [1.0, 0.0, 0.0, 0.0]


def test_initial_eps_is_origin():
    assert initial_eps() == [(0.0, 0.0, 0.0)]


def test_one_box_adds_three_forward_corners():
    eps = update_eps_for_new_box(initial_eps(), (0.0, 0.0, 0.0, 1.0, 1.0, 1.0))
    # Origin is on the corner (not strictly inside), so it's kept;
    # three new corners are added.
    assert (1.0, 0.0, 0.0) in eps
    assert (0.0, 1.0, 0.0) in eps
    assert (0.0, 0.0, 1.0) in eps


def test_ep_strictly_inside_is_removed():
    eps = [(0.5, 0.5, 0.5), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]
    out = update_eps_for_new_box(eps, (0.0, 0.0, 0.0, 1.0, 1.0, 1.0))
    assert (0.5, 0.5, 0.5) not in out
    assert (0.0, 0.0, 0.0) in out  # boundary corner kept
    assert (1.0, 0.0, 0.0) in out


def test_update_is_idempotent_for_repeat_placement():
    aabb = (0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
    once = update_eps_for_new_box(initial_eps(), aabb)
    twice = update_eps_for_new_box(once, aabb)
    assert once == twice


def test_derive_from_empty_state():
    assert derive_eps_from_state(SimState()) == [(0.0, 0.0, 0.0)]


def test_derive_from_state_matches_incremental():
    state = SimState()
    apply_placement(state, "a", (1.0, 1.0, 1.0), (0.5, 0.5, 0.5), IDENTITY)
    apply_placement(state, "b", (0.5, 0.5, 0.5), (1.25, 0.25, 0.25), IDENTITY)

    derived = derive_eps_from_state(state)
    incremental = initial_eps()
    for box in state.placed_boxes:
        incremental = update_eps_for_new_box(incremental, box.aabb())
    assert derived == incremental


def test_generate_candidates_empty_state_one_cube():
    state = SimState()
    cands = generate_candidates(state, (1.0, 1.0, 1.0))
    # Only one EP (origin) and 6 orientations, but a cube has identical world dims
    # for every orientation → deduped to a single candidate.
    assert len(cands) == 1
    c = cands[0]
    assert c.aabb == (0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
    assert c.position == (0.5, 0.5, 0.5)


def test_generate_candidates_enumerates_orientations_for_asymmetric_box():
    state = SimState()
    cands = generate_candidates(state, (0.4, 0.6, 0.8))
    # 6 orientations produce 6 distinct (wdx, wdy, wdz) triples for all-distinct dims.
    dims = {c.world_dims for c in cands}
    assert len(dims) == 6


def test_generate_candidates_truck_bounds_filter():
    state = SimState()
    # Box larger than truck depth → no orientation fits.
    cands = generate_candidates(state, (3.0, 3.0, 3.0))
    assert cands == []


def test_generate_candidates_stacking_gravity_snap():
    state = SimState()
    apply_placement(state, "a", (1.0, 1.0, 0.3), (0.5, 0.5, 0.15), IDENTITY)
    # After placing a 1×1×0.3 box on the floor, EP (0,0,0.3) should yield a
    # candidate whose base_z = 0.3 (snapped to the top of A when the footprint
    # overlaps it).
    cands = generate_candidates(state, (1.0, 1.0, 0.4))
    top_candidates = [c for c in cands if c.ep == (0.0, 0.0, 0.3)]
    assert top_candidates, "expected a candidate originating at top-of-A EP"
    c = top_candidates[0]
    assert c.aabb[2] == pytest.approx(0.3)
    assert c.aabb[5] == pytest.approx(0.7)


def test_generate_candidates_rejects_over_ceiling():
    state = SimState()
    apply_placement(state, "a", (1.0, 1.0, 2.5), (0.5, 0.5, 1.25), IDENTITY)
    cands = generate_candidates(state, (1.0, 1.0, 0.5))
    # Stacking onto top of A would land at z1 = 2.5 + 0.5 = 3.0 > truck ceiling 2.75.
    top_candidates = [c for c in cands if c.aabb[2] >= 2.4]
    assert top_candidates == []


def test_generate_candidates_dedupe_key_includes_world_dims():
    """Two orientations producing identical (wdx,wdy,wdz) at the same EP must
    collapse to a single candidate, so the scorer doesn't evaluate redundant
    placements.
    """
    state = SimState()
    # (0.5, 0.5, 0.3) has two orientations that both yield world dims (0.5, 0.5, 0.3):
    # perm (0,1,2) — identity; and perm (1,0,2) — Rz90 (swaps equal x,y dims).
    cands = generate_candidates(state, (0.5, 0.5, 0.3))
    dims = [c.world_dims for c in cands]
    # Three unique world-dim triples: (0.5,0.5,0.3), (0.5,0.3,0.5), (0.3,0.5,0.5)
    assert len(set(dims)) == 3
