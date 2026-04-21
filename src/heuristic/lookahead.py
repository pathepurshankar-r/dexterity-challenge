"""1-step lookahead over the top-K candidates for the current box.

For each of the top-K scored candidates for the current box, the sim state
is cloned, the candidate is applied, and the best achievable score for the
**next** box on the resulting state is found. The combined score is
``current_score + lambda * next_best_score``.

Clone cost per candidate: one heightmap copy (≈50 KB memcpy) + a shallow
copy of ``placed_boxes``. ~100 µs. With K=5 and ~50 next-box candidates
each also feature-scored, expect ~5-15 ms / placement decision on top of
the current-box scoring — acceptable against the ~200 ms /place network
RTT.
"""
from __future__ import annotations

import copy

from src.geometry.extreme_points import Candidate, generate_candidates
from src.heuristic.scorer import rank_candidates, score
from src.sim.simulator import SimState, apply_placement


def pick_with_lookahead(
    state: SimState,
    current_box_dims: tuple[float, float, float],
    next_box_dims: tuple[float, float, float] | None,
    weights: dict[str, float],
    *,
    top_k: int = 5,
    lambda_: float = 0.5,
    support_threshold: float = 0.7,
) -> Candidate | None:
    """Return the candidate with the best (current + λ·best-next) score, or
    None if no candidate satisfies the support threshold.
    """
    current_candidates = generate_candidates(state, current_box_dims)
    ranked_now = rank_candidates(
        state, current_candidates, weights,
        support_threshold=support_threshold,
        next_box_dims=next_box_dims,
    )
    if not ranked_now:
        return None
    if next_box_dims is None or lambda_ == 0.0:
        return ranked_now[0][1]

    top = ranked_now[:top_k]
    best_total = -float("inf")
    best_cand: Candidate | None = None

    for cur_score, cand, _feats in top:
        fork = _clone_state(state)
        try:
            apply_placement(
                fork,
                "lookahead_box",
                # use the current box's body dims; orientation picks world dims.
                # We recover body dims by inverting the perm.
                _body_dims_from_candidate(cand, current_box_dims),
                cand.position,
                list(cand.orientation.quaternion),
            )
        except Exception:
            # apply_placement may reject a candidate in the fork even though
            # generate_candidates let it through (e.g., support threshold with
            # enforce_stability). Skip and continue.
            continue

        next_cands = generate_candidates(fork, next_box_dims)
        ranked_next = rank_candidates(
            fork, next_cands, weights,
            support_threshold=support_threshold,
            next_box_dims=None,
        )
        best_next = ranked_next[0][0] if ranked_next else 0.0
        combined = cur_score + lambda_ * best_next
        if combined > best_total:
            best_total = combined
            best_cand = cand

    return best_cand


def _clone_state(state: SimState) -> SimState:
    return SimState(
        heightmap=state.heightmap.copy(),
        placed_boxes=list(state.placed_boxes),
        max_x_reached=state.max_x_reached,
        sum_volume=state.sum_volume,
    )


def _body_dims_from_candidate(
    cand: Candidate, current_body_dims: tuple[float, float, float]
) -> tuple[float, float, float]:
    """Return the body-frame dims for the current box.

    The candidate carries the orientation, and ``current_body_dims`` is the
    raw dim triple as received from the API / box sequence. apply_placement
    expects body dims, not world dims — pass through unchanged.
    """
    return tuple(current_body_dims)  # type: ignore[return-value]
