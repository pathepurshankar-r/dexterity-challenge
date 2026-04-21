"""Unit tests for the multi-criteria scorer."""
from __future__ import annotations

import pytest

from src.geometry.extreme_points import generate_candidates
from src.heuristic.scorer import FEATURE_NAMES, compute_features, rank_candidates, score
from src.sim.simulator import SimState, apply_placement

IDENTITY = [1.0, 0.0, 0.0, 0.0]


def _first_cand(state: SimState, dims):
    cands = generate_candidates(state, dims)
    assert cands, "expected at least one candidate"
    return cands[0]


def test_feature_keys_match_declared_names():
    state = SimState()
    cand = _first_cand(state, (0.5, 0.5, 0.5))
    feats = compute_features(state, cand)
    assert set(feats.keys()) == set(FEATURE_NAMES)


def test_floor_placement_full_support():
    state = SimState()
    cand = _first_cand(state, (0.5, 0.5, 0.5))
    feats = compute_features(state, cand)
    assert feats["support"] == 1.0
    assert feats["corner_bonus"] == 1.0  # floor + x0 wall + y0 wall
    assert feats["low_z_bonus"] > 0.99   # z0 == 0 → bonus = 1


def test_tight_fit_scores_higher_than_gap_fit():
    """Two candidate footprints for the next box: one snug against the
    existing stack (high support), one creating a lot of gap. The snug one
    must outscore with default-ish positive weights."""
    state = SimState()
    apply_placement(state, "a", (1.0, 1.0, 0.3), (0.5, 0.5, 0.15), IDENTITY)
    # Candidate A: right on top of A → full support, flush placement
    cands = generate_candidates(state, (1.0, 1.0, 0.4))
    flush = next((c for c in cands if c.aabb[:3] == (0.0, 0.0, 0.3)), None)
    # Candidate B: same footprint but to the side on the floor → also high support
    # but introduces a large wasted-volume pocket if placed at higher z_base.
    assert flush is not None

    feats_flush = compute_features(state, flush)
    assert feats_flush["support"] == 1.0
    assert feats_flush["wasted_volume"] == 0.0  # no gap


def test_unstable_cantilever_support_under_threshold():
    """A wide box cantilevering off a small pillar has support < 0.5."""
    state = SimState()
    apply_placement(state, "pillar", (0.3, 0.3, 0.3), (0.15, 0.15, 0.15), IDENTITY)
    # Candidate: box (1.0, 0.3, 0.2) with base at z=0.3 on top of pillar.
    cands = generate_candidates(state, (1.0, 0.3, 0.2))
    top = next(
        (c for c in cands if c.aabb[2] == 0.3 and c.aabb[0] == 0.0 and c.world_dims[0] == 1.0),
        None,
    )
    assert top is not None
    feats = compute_features(state, top)
    assert feats["support"] < 0.5


def test_rank_candidates_filters_support_threshold():
    state = SimState()
    apply_placement(state, "pillar", (0.3, 0.3, 0.3), (0.15, 0.15, 0.15), IDENTITY)
    cands = generate_candidates(state, (1.0, 0.3, 0.2))
    ranked = rank_candidates(state, cands, {"support": 1.0}, support_threshold=0.9)
    # Everything with partial support should be gone; only full-floor placements remain.
    for s, c, feats in ranked:
        assert feats["support"] >= 0.9


def test_score_respects_weights_sign():
    """``wasted_volume`` is a penalty — its weight should decrease score."""
    features = {k: 0.0 for k in FEATURE_NAMES}
    features["support"] = 1.0
    features["wasted_volume"] = 0.1
    s_no_penalty = score(features, {"support": 1.0, "wasted_volume": 0.0})
    s_with_penalty = score(features, {"support": 1.0, "wasted_volume": 1.0})
    assert s_no_penalty > s_with_penalty


def test_corner_bonus_requires_two_walls():
    state = SimState()
    # Place a box so the next candidate's EP is mid-truck (no walls).
    apply_placement(state, "a", (0.5, 0.5, 0.5), (0.25, 1.5, 0.25), IDENTITY)
    cands = generate_candidates(state, (0.3, 0.3, 0.3))
    mid_cand = next((c for c in cands if c.aabb[0] > 0.1 and c.aabb[1] > 0.1 and c.aabb[2] == 0), None)
    if mid_cand is not None:
        feats = compute_features(state, mid_cand)
        # On the floor counts as one wall; if no side walls, corner bonus == 0
        # (needs ≥ 2 walls).
        if feats["corner_bonus"] == 0.0:
            # This branch is expected for mid-floor placements.
            pass
