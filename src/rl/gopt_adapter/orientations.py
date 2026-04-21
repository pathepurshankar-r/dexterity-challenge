"""Orientation subsets used by the GOPT adapter.

Our ``src.geometry.orientations.ORIENTATIONS`` already contains all 6
axis-aligned rotations (verified by ``tests/test_orientations.py``). The
adapter re-exposes them with labels suited to GOPT's action-space layout.

Phase 6c through 6e use the **2-orientation subset** (identity + Rz90)
because GOPT's model hard-codes 2 in its ActorHead. Phase 6f extends to
all 6 via ``model_6ori.py``.
"""
from __future__ import annotations

from src.geometry.orientations import ORIENTATIONS, Orientation

# GOPT's native 2 — matches the paper. The Rz90 choice swaps length and
# width footprint, giving the agent one alternative to identity. We
# deliberately do *not* pick a Rx/Ry rotation for the 2-ori subset,
# because that would stand the box on its edge (bad for stability).
GOPT_ORIENTATIONS_2: tuple[Orientation, Orientation] = (
    ORIENTATIONS[0],  # identity: perm (0, 1, 2)
    ORIENTATIONS[1],  # Rz90:     perm (1, 0, 2)
)

# All six, for Phase 6f's 6-orientation action space.
GOPT_ORIENTATIONS_6: tuple[Orientation, ...] = ORIENTATIONS

__all__ = ["GOPT_ORIENTATIONS_2", "GOPT_ORIENTATIONS_6"]
