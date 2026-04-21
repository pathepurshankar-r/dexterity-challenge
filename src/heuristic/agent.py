"""Heuristic agents.

* ``ExtremePointsDBLFAgent`` (Phase 3) — Extreme-Points + Deepest-Bottom-
  Left-Front tiebreak. Baseline: prefers the lowest z, then smallest x,
  then smallest y.
* ``MultiCriteriaAgent`` (Phase 4) — same candidate generator, scored by
  ``src.heuristic.scorer`` with 8 weighted features, optional 1-step
  lookahead over the next box, ``support_threshold`` rejection, and a
  density-drop /stop heuristic.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Any

from src.geometry.extreme_points import (
    Candidate,
    derive_eps_from_state,
    generate_candidates,
)
from src.heuristic.lookahead import pick_with_lookahead
from src.heuristic.scorer import rank_candidates


@dataclass
class ExtremePointsDBLFAgent:
    """Extreme-Points + front-anchored Deepest-Bottom-Left tiebreak.

    Tiebreak changed from the textbook ``(z_base, x_base, y_base)`` to
    ``(z_base, x_right_face, y_base)``. Rationale: the API's density
    formula uses ``max_x_reached`` in the denominator, so every millimetre
    the pack extends forward costs density directly. The original
    ``x_base`` tiebreak only cares about where a box *starts*, but two
    candidates starting at the same x can have very different *right*
    faces (e.g., long-axis-along-x vs short-axis-along-x). Sorting on
    ``x_right_face`` picks the one that reaches forward the least —
    minimises denominator growth. In compete mode we saw ``max_x`` climb
    to 2.0 m (full truck depth) in just 87 placements because physics
    drifts each placed box forward a few mm and DBLF re-anchored on the
    drifted EP; the x1 tiebreak pulls candidates back toward the front
    wall even when the EP drifts.
    """

    def reset(self) -> None:  # parity with stateful agents
        return None

    def __call__(
        self, current_box: dict[str, Any], next_box: dict[str, Any] | None, state: Any
    ) -> tuple[tuple[float, float, float], list[float]] | None:
        eps = derive_eps_from_state(state)
        candidates = generate_candidates(state, current_box["dimensions"], eps=eps)
        if not candidates:
            return None  # /stop — can't fit the current box anywhere
        best = self._pick(candidates)
        return best.position, list(best.orientation.quaternion)

    @staticmethod
    def _pick(candidates: list[Candidate]) -> Candidate:
        # (z_base, x_right_face, y_base) — floor first, then front-anchored,
        # then left-anchored. Among orientations at the same EP, the one with
        # the smallest world x-extent wins (short side of the box facing depth).
        return min(
            candidates,
            key=lambda c: (c.aabb[2], c.aabb[3], c.aabb[1]),
        )


DEFAULT_WEIGHTS: dict[str, float] = {
    "surface_contact": 1.0,
    "wasted_volume": 1.0,
    "support": 1.0,
    "height_variance": 0.5,
    "corner_bonus": 0.5,
    "low_z_bonus": 0.5,
    "front_anchor": 1.0,
    "next_box_fit": 0.5,
}


@dataclass
class MultiCriteriaAgent:
    """Phase-4 scorer agent.

    * ``weights`` — feature weights. Defaults mirror ``configs/heuristic.yaml``.
    * ``support_threshold`` — candidates below this are filtered out.
      Promotes stable placements in compete mode.
    * ``top_k`` / ``lambda_`` — 1-step lookahead settings; pass ``top_k=1`` or
      ``lambda_=0`` to disable lookahead.
    * ``stop_window`` / ``stop_peak_drop`` — call ``/stop`` if density has
      fallen more than ``stop_peak_drop`` below the running peak over the
      last ``stop_window`` placements.

    The agent tracks its own density history so the /stop decision is stable
    regardless of how the runner drives it.
    """

    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    support_threshold: float = 0.7
    top_k: int = 5
    lambda_: float = 0.5
    stop_window: int = 5
    # Default /stop disabled — the real API sequence is 900+ boxes and density
    # fluctuates substantially during the first ~100 placements before the
    # pack stabilises. Lower this from 1.0 to enable (0.03 is the plan's
    # suggested value; pair it with a much larger stop_min_placements like 200).
    stop_peak_drop: float = 1.0
    stop_min_placements: int = 50
    max_candidates: int = 64  # DBLF pre-filter cap, see scorer.rank_candidates
    _history: list[float] = field(default_factory=list, repr=False)
    _peak: float = field(default=0.0, repr=False)

    def reset(self) -> None:
        self._history.clear()
        self._peak = 0.0

    def __call__(
        self, current_box: dict[str, Any], next_box: dict[str, Any] | None, state: Any
    ) -> tuple[tuple[float, float, float], list[float]] | None:
        # Update running density stats before deciding
        cur_density = state.density
        self._history.append(cur_density)
        if cur_density > self._peak:
            self._peak = cur_density

        if self._should_stop():
            return None

        next_dims = tuple(next_box["dimensions"]) if next_box else None  # type: ignore[assignment]
        cur_dims = tuple(current_box["dimensions"])

        if self.top_k > 1 and self.lambda_ > 0.0:
            best = pick_with_lookahead(
                state, cur_dims, next_dims, self.weights,
                top_k=self.top_k, lambda_=self.lambda_,
                support_threshold=self.support_threshold,
                max_candidates=self.max_candidates,
            )
        else:
            candidates = generate_candidates(state, cur_dims)
            ranked = rank_candidates(
                state, candidates, self.weights,
                support_threshold=self.support_threshold,
                next_box_dims=next_dims,
                max_candidates=self.max_candidates,
            )
            best = ranked[0][1] if ranked else None

        if best is None:
            return None
        return best.position, list(best.orientation.quaternion)

    def _should_stop(self) -> bool:
        if len(self._history) < max(self.stop_window, self.stop_min_placements):
            return False
        recent = self._history[-self.stop_window:]
        if self._peak <= 0:
            return False
        dropped = self._peak - min(recent[-1], statistics.mean(recent))
        return dropped > self.stop_peak_drop
