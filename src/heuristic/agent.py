"""Phase-3 heuristic agent: Extreme-Points candidate generator + Deepest-Bottom-
Left-Front tiebreak.

The DBLF rule picks the candidate with the lowest z_base, then smallest x,
then smallest y — prefers filling the floor tightly before stacking, and
anchors new boxes against the forward wall first. This is the baseline
before Phase-4 multi-criteria scoring.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.geometry.extreme_points import (
    Candidate,
    derive_eps_from_state,
    generate_candidates,
)


@dataclass
class ExtremePointsDBLFAgent:
    """Stateless — derives EPs from the placed-box history on every call."""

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
        # Deepest-Bottom-Left-Front: lowest z_base, then smallest x, then smallest y.
        return min(
            candidates,
            key=lambda c: (c.aabb[2], c.aabb[0], c.aabb[1]),
        )
