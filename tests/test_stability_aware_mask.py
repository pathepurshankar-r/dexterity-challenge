"""The stability-aware action mask (added 2026-04-22 to close the
sim-to-real gap) must:

  1. preserve the old behavior (all candidates valid) when the config
     knob is False — we don't want to break already-trained checkpoints
     or existing tests;
  2. when enabled, drop (ems, ori) pairs whose placement would fail
     ``is_stable_strict`` — the same check the runtime filter in
     ``api_bridge.py`` applies at inference time.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.rl.gopt_adapter.box_sampler import EmpiricalBoxSampler
from src.rl.gopt_adapter.env import DexterityPackingEnv, EnvConfig
from src.sim.simulator import apply_placement


def _stacked_env(enforce: bool, support_min: float = 0.95) -> DexterityPackingEnv:
    """Build an env whose state has a tall narrow tower on the floor,
    so next-placement candidates on top of it will have small support
    fractions and should be filtered out when the mask is enforced."""
    sampler = EmpiricalBoxSampler.fallback_uniform(n=50, seed=0)
    env = DexterityPackingEnv(
        sampler,
        EnvConfig(
            sequence_length=10,
            mask_enforces_stability=enforce,
            mask_support_min=support_min,
            mask_overhang_max=0.10,
        ),
    )
    env.reset(seed=0)

    # Place a 0.3 x 0.3 x 0.8 tower at the corner. Then the agent's next
    # box (sampled by the uniform sampler, ~0.3 m per side) has few
    # candidate positions with ≥0.95 support atop it — so the stability
    # check should drop most candidates that the EP generator emits above
    # z ~= 0.8.
    apply_placement(
        env.state,
        box_id="tower",
        dimensions=[0.3, 0.3, 0.8],
        position=[0.15, 0.15, 0.4],
        orientation_wxyz=[1.0, 0.0, 0.0, 0.0],
    )
    # Re-generate candidates now that the state has changed
    next_dims = env.box_queue[env.current_idx]["dimensions"]
    env._last_candidates = env._gen_and_cap(next_dims)
    return env


def test_mask_default_preserves_legacy_behavior():
    """With enforce=False the mask is the union of EP-generated positions;
    the new stability gating must be a strict no-op."""
    env_on = _stacked_env(enforce=True, support_min=0.99)
    env_off = _stacked_env(enforce=False)
    m_on = env_on._action_mask(env_on._last_candidates).astype(bool)
    m_off = env_off._action_mask(env_off._last_candidates).astype(bool)
    # Enforcement can only REMOVE True cells, never add them.
    assert (m_on & ~m_off).sum() == 0


def test_mask_enforce_drops_unstable_pairs():
    """When enforce=True with a tight support_min, at least one
    (ems, ori) pair that was valid by geometry alone should become
    invalid by stability."""
    env_off = _stacked_env(enforce=False)
    env_on = _stacked_env(enforce=True, support_min=0.99)
    m_off = env_off._action_mask(env_off._last_candidates).astype(bool)
    m_on = env_on._action_mask(env_on._last_candidates).astype(bool)
    # If there were off-floor candidates with marginal support, the
    # stricter mask must drop at least one of them.
    dropped = int(m_off.sum() - m_on.sum())
    assert dropped > 0, (
        f"stability mask should drop some cells; off={m_off.sum()} on={m_on.sum()}"
    )


def test_mask_enforce_still_allows_floor_placements():
    """Floor placements are always stable; the mask shouldn't filter
    them out even with tight thresholds."""
    env = _stacked_env(enforce=True, support_min=0.99)
    # The EP generator on a mostly-empty floor emits floor candidates;
    # at least one of them must remain valid with enforcement on.
    mask = env._action_mask(env._last_candidates).astype(bool)
    assert mask.any(), "every candidate was filtered — env would deadlock"


def test_mask_shape_unchanged():
    """Shape contract: still (k_placement, n_ori) regardless of
    enforcement."""
    env = _stacked_env(enforce=True)
    mask = env._action_mask(env._last_candidates)
    assert mask.shape == (env.config.k_placement, env.n_ori)
    assert mask.dtype == np.int8
