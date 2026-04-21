"""GOPT adapter — glue between our sim/candidates and GOPT's Packing Transformer.

Entry points:
* ``DexterityPackingEnv`` — Gymnasium env wrapping ``SimState``.
* ``EmpiricalBoxSampler`` — samples box sequences from scraped distribution.
* ``compute_step_reward`` / ``RewardConfig`` — reward formulation A/B (Phase 6d).
* ``GOPT_ORIENTATIONS_2`` — the 2-orientation subset used in Phase 6c/6d/6e.
  Phase 6f extends to all 6 via ``model_6ori.py``.
"""
from __future__ import annotations

from src.rl.gopt_adapter.box_sampler import EmpiricalBoxSampler
from src.rl.gopt_adapter.orientations import GOPT_ORIENTATIONS_2, GOPT_ORIENTATIONS_6

__all__ = [
    "EmpiricalBoxSampler",
    "GOPT_ORIENTATIONS_2",
    "GOPT_ORIENTATIONS_6",
]
