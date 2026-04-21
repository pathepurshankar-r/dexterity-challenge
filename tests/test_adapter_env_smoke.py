"""Phase 6c gate: 100 random-policy episodes complete without crash,
mean density ≥ 0.10."""
from __future__ import annotations

import random

import numpy as np
import pytest

from src.rl.gopt_adapter.box_sampler import EmpiricalBoxSampler
from src.rl.gopt_adapter.env import DexterityPackingEnv, EnvConfig


def _random_masked_action(env, obs) -> int:
    mask = obs["action_mask"]  # (k, n_ori)
    valid = [
        ems_idx * env.n_ori + ori_idx
        for ems_idx in range(mask.shape[0])
        for ori_idx in range(mask.shape[1])
        if mask[ems_idx, ori_idx]
    ]
    if not valid:
        # every placement invalid — pick anything so the env ends the episode.
        return 0
    return random.choice(valid)


def test_env_obs_space_shapes():
    sampler = EmpiricalBoxSampler.fallback_uniform(n=500)
    env = DexterityPackingEnv(sampler, EnvConfig(sequence_length=40))
    obs, _ = env.reset(seed=0)
    assert obs["heightmap"].shape == (1, 100, 130)
    assert obs["current_box_dims"].shape == (2, 3)
    assert obs["ems_list"].shape == (80, 6)
    assert obs["action_mask"].shape == (80, 2)


def test_env_step_returns_well_formed_transition():
    sampler = EmpiricalBoxSampler.fallback_uniform(n=500)
    env = DexterityPackingEnv(sampler, EnvConfig(sequence_length=40))
    obs, _ = env.reset(seed=1)
    action = _random_masked_action(env, obs)
    next_obs, reward, terminated, truncated, info = env.step(action)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    for key in obs:
        assert key in next_obs, f"missing key {key} in next_obs"


def test_env_100_random_episodes_no_crash_and_nontrivial_density():
    """Phase 6c gate."""
    sampler = EmpiricalBoxSampler.fallback_uniform(n=2000, seed=0)
    env = DexterityPackingEnv(sampler, EnvConfig(sequence_length=80))
    random.seed(42)
    densities: list[float] = []
    unstable = 0
    for ep in range(100):
        obs, _ = env.reset(seed=ep)
        for _ in range(200):  # hard loop cap
            action = _random_masked_action(env, obs)
            obs, r, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        densities.append(float(obs["current_density"][0]))
        if info.get("invalid_action") or info.get("placement_error"):
            unstable += 1
    mean = float(np.mean(densities))
    print(f"\n[phase 6c smoke] mean density over 100 random eps = {mean:.4f}  "
          f"(min {min(densities):.4f}, max {max(densities):.4f}, invalid/err {unstable}/100)")
    assert mean > 0.10, f"gate fail: mean density {mean:.4f} < 0.10"
