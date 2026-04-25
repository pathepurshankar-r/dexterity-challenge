"""Pure-PyTorch PPO trainer with Policy Drifting (O4M-SP paper, Sec. 4.2).

Policy Drifting modifies the standard PPO gradient update to prevent entropy
collapse in the early stages of training, where high-variance gradient
estimates would otherwise push the policy into a degenerate deterministic
solution before the value function stabilises.

Two modifications (paper Eq. 5-7):
  1. High-covariance node filtering: at each update, compute Cov(log π, A)
     per state in the batch. States where this exceeds ``drift_threshold``
     are "high-cov nodes". Only a random fraction ``phi`` of high-cov nodes
     contribute their PPO gradient; the rest receive zero gradient.
  2. First-step penalty: states where the box index ≤ 10 (early placement)
     get an additional KL-divergence penalty ``beta * KL(π, π_old)`` to
     prevent the policy from committing to a suboptimal packing order before
     the value function has warmed up.

Everything else is standard PPO:
    - GAE (γ=0.99, λ=0.95)
    - Clipped ratio objective (clip_eps=0.2)
    - Value function coefficient 0.5
    - Entropy coefficient (annealed 0.01 → 0.001)
    - AdamW + cosine LR schedule

Checkpoints saved every ``checkpoint_every`` environment steps.
TensorBoard events logged under ``log_dir/tb/``.
"""
from __future__ import annotations

import logging
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter

from src.model.stable_packer import StablePacker
from src.rl.environment import DexterityPackingEnv, EnvConfig

log = logging.getLogger(__name__)


def _diag(msg: str) -> None:
    """Diagnostic print — flushes immediately, goes to stderr, timestamps in seconds."""
    print(f"[diag {time.strftime('%H:%M:%S')}] {msg}", flush=True, file=sys.stderr)


@dataclass
class TrainerConfig:
    # Environment
    env: EnvConfig = field(default_factory=EnvConfig)
    n_envs: int = 16              # parallel env copies (via Python threads/vectorised)

    # PPO core
    total_steps: int = 15_000_000
    rollout_steps: int = 2048     # steps per env per rollout
    n_epochs: int = 4             # PPO update epochs per rollout
    batch_size: int = 256
    clip_eps: float = 0.2
    gamma: float = 0.99
    gae_lambda: float = 0.95
    vf_coeff: float = 0.5
    ent_coeff_start: float = 0.01
    ent_coeff_end: float = 0.001
    max_grad_norm: float = 0.5

    # Policy Drifting
    drift_threshold: float = 0.1  # Cov(log π, A) threshold
    phi: float = 0.2              # fraction of high-cov nodes that keep gradient
    beta: float = 0.05            # first-step KL penalty weight
    first_step_horizon: int = 10  # box_idx ≤ this is "first-step"

    # Model
    d_model: int = 256
    n_heads: int = 8
    n_blocks: int = 8
    ffn_dim: int = 512
    dropout: float = 0.1

    # Optimiser
    lr: float = 1e-4
    lr_min: float = 1e-6
    weight_decay: float = 1e-4

    # Checkpointing / logging
    log_dir: str = "checkpoints/o4m"
    checkpoint_every: int = 2_000_000
    resume: str | None = None   # path to .pt checkpoint to resume from
    seed: int = 42

    # Hardware
    device: str = "auto"


@dataclass
class Rollout:
    obs: list[dict[str, Tensor]]      # T × env obs
    actions: Tensor                   # (T * n_envs,)
    log_probs_old: Tensor             # (T * n_envs,)
    rewards: Tensor                   # (T * n_envs,)
    values: Tensor                    # (T * n_envs,)
    dones: Tensor                     # (T * n_envs,) bool
    advantages: Tensor                # (T * n_envs,) — GAE
    returns: Tensor                   # (T * n_envs,) — GAE + values
    step_indices: Tensor              # (T * n_envs,) — box_idx in episode (for first-step)


class EpisodeStats:
    """Accumulates per-episode returns, lengths, and densities across envs."""
    def __init__(self, n_envs: int) -> None:
        self._ep_returns = [0.0] * n_envs
        self._ep_lengths = [0] * n_envs
        self.completed: list[dict] = []  # list of {return, length, density}

    def step(self, rewards: list[float], dones: list[bool], infos: list[dict]) -> None:
        for i, (r, done, info) in enumerate(zip(rewards, dones, infos)):
            self._ep_returns[i] += r
            self._ep_lengths[i] += 1
            if done:
                self.completed.append({
                    "return": self._ep_returns[i],
                    "length": self._ep_lengths[i],
                    "density": info.get("density", float("nan")),
                })
                self._ep_returns[i] = 0.0
                self._ep_lengths[i] = 0

    def drain(self) -> list[dict]:
        out = self.completed
        self.completed = []
        return out


class VecEnv:
    """Minimal synchronous vectorised env (no subprocess — avoids pickle issues)."""

    def __init__(self, cfg: EnvConfig, n_envs: int, seed: int = 0) -> None:
        self.envs = [
            DexterityPackingEnv(EnvConfig(**{**cfg.__dict__, "seed": seed + i}))
            for i in range(n_envs)
        ]
        self.n_envs = n_envs
        self._obs: list[dict] = [{}] * n_envs
        self._step_counts = [0] * n_envs
        self.ep_stats = EpisodeStats(n_envs)

    def reset(self) -> list[dict]:
        self._obs = []
        self._step_counts = [0] * self.n_envs
        for env in self.envs:
            obs, _ = env.reset()
            self._obs.append(obs)
        return self._obs

    def step(self, actions: list[int]) -> tuple[list[dict], list[float], list[bool]]:
        obs_list, rew_list, done_list, info_list = [], [], [], []
        for i, (env, a) in enumerate(zip(self.envs, actions)):
            obs, r, done, trunc, info = env.step(a)
            self._step_counts[i] += 1
            if done or trunc:
                obs, _ = env.reset()
                self._step_counts[i] = 0
            obs_list.append(obs)
            rew_list.append(r)
            done_list.append(done or trunc)
            info_list.append(info)
        self.ep_stats.step(rew_list, done_list, info_list)
        self._obs = obs_list
        return obs_list, rew_list, done_list

    @property
    def current_obs(self) -> list[dict]:
        return self._obs

    @property
    def step_counts(self) -> list[int]:
        return self._step_counts


def _stack_obs(obs_list: list[dict], device: torch.device) -> dict[str, Tensor]:
    """Stack a list of obs dicts (numpy arrays or CPU tensors) into batched device tensors."""
    keys = obs_list[0].keys()
    out = {}
    for k in keys:
        items = [o[k] for o in obs_list]
        # Handle both numpy arrays (from env) and tensors (should be CPU by now)
        if isinstance(items[0], np.ndarray):
            arr = np.stack(items, axis=0)
            t = torch.from_numpy(arr).to(device)
        else:
            t = torch.stack([x.cpu() if isinstance(x, Tensor) else torch.as_tensor(x) for x in items]).to(device)
        if k == "action_mask":
            t = t.bool()
        out[k] = t
    return out


def _sample_action(log_probs: Tensor) -> tuple[Tensor, Tensor]:
    """Sample an action from the log-probability distribution."""
    dist = torch.distributions.Categorical(logits=log_probs)
    action = dist.sample()
    return action, log_probs.gather(1, action.unsqueeze(1)).squeeze(1)


_FIRST_ROLLOUT_LOGGED = False

@torch.no_grad()
def _collect_rollout(
    model: StablePacker,
    vec_env: VecEnv,
    cfg: TrainerConfig,
    device: torch.device,
) -> Rollout:
    global _FIRST_ROLLOUT_LOGGED
    T = cfg.rollout_steps
    n = cfg.n_envs

    all_obs: list[dict[str, Tensor]] = []
    all_actions: list[Tensor] = []
    all_log_probs: list[Tensor] = []
    all_rewards: list[Tensor] = []
    all_values: list[Tensor] = []
    all_dones: list[Tensor] = []
    all_step_idx: list[Tensor] = []

    obs_list = vec_env.current_obs

    for t in range(T):
        if not _FIRST_ROLLOUT_LOGGED and t == 0:
            _diag(f"_collect_rollout: first step, stacking obs (n_envs={len(obs_list)})...")
        obs_t = _stack_obs(obs_list, device)
        if not _FIRST_ROLLOUT_LOGGED and t == 0:
            _diag(f"_collect_rollout: first step, calling model(obs_t)...")
        log_probs_all, values = model(obs_t)
        if not _FIRST_ROLLOUT_LOGGED and t == 0:
            if device.type == "cuda":
                torch.cuda.synchronize()
            _diag(f"_collect_rollout: first model() done; sampling action")

        actions, log_probs_taken = _sample_action(log_probs_all)

        all_obs.append(obs_t)
        all_actions.append(actions)
        all_log_probs.append(log_probs_taken)
        all_values.append(values)
        all_step_idx.append(torch.tensor(vec_env.step_counts, device=device))

        action_list = actions.cpu().tolist()
        obs_list, rewards, dones = vec_env.step(action_list)

        all_rewards.append(torch.tensor(rewards, device=device, dtype=torch.float32))
        all_dones.append(torch.tensor(dones, device=device, dtype=torch.float32))

        if not _FIRST_ROLLOUT_LOGGED and t == 0:
            _diag(f"_collect_rollout: first env.step() done; T={T} continues...")

    if not _FIRST_ROLLOUT_LOGGED:
        _diag(f"_collect_rollout: T={T} steps done; computing GAE + flatten...")
        _FIRST_ROLLOUT_LOGGED = True

    # Bootstrap value for last state
    obs_last = _stack_obs(obs_list, device)
    _, last_values = model(obs_last)

    # GAE
    rewards_t = torch.stack(all_rewards)  # (T, n)
    values_t = torch.stack(all_values)    # (T, n)
    dones_t = torch.stack(all_dones)      # (T, n)

    advantages = torch.zeros_like(rewards_t)
    gae = torch.zeros(n, device=device)
    for t in reversed(range(T)):
        next_val = last_values if t == T - 1 else values_t[t + 1]
        delta = rewards_t[t] + cfg.gamma * next_val * (1 - dones_t[t]) - values_t[t]
        gae = delta + cfg.gamma * cfg.gae_lambda * (1 - dones_t[t]) * gae
        advantages[t] = gae

    returns = advantages + values_t

    # Flatten (T*n,)
    flat = lambda x: x.reshape(-1)
    # Flatten obs list — detach to CPU numpy so _stack_obs works on any device
    flat_obs: list[dict[str, np.ndarray]] = []
    for step_obs in all_obs:
        for i in range(n):
            flat_obs.append({k: v[i].cpu().numpy() for k, v in step_obs.items()})

    return Rollout(
        obs=flat_obs,
        actions=torch.stack(all_actions).reshape(-1),
        log_probs_old=torch.stack(all_log_probs).reshape(-1),
        rewards=flat(rewards_t),
        values=flat(values_t),
        dones=flat(dones_t).bool(),
        advantages=flat(advantages),
        returns=flat(returns),
        step_indices=torch.stack(all_step_idx).reshape(-1),
    )


def _policy_drifting_mask(
    log_probs_all: Tensor,    # (B, N_cand)
    advantages: Tensor,        # (B,)
    cfg: TrainerConfig,
    device: torch.device,
) -> Tensor:
    """Returns a (B,) boolean mask: True where the PPO gradient should flow.

    High-cov nodes (Cov(log π, A) > threshold) are subsampled to fraction φ.
    """
    # Per-sample covariance proxy: log_π_a * A (centred)
    with torch.no_grad():
        mean_lp = log_probs_all.mean(dim=1, keepdim=True)
        mean_a = advantages.mean()
        cov = ((log_probs_all - mean_lp) * (advantages.unsqueeze(1) - mean_a)).mean(dim=1)

    high_cov = cov.abs() > cfg.drift_threshold
    keep = torch.ones(log_probs_all.size(0), dtype=torch.bool, device=device)

    if high_cov.any():
        n_high = high_cov.sum().item()
        n_keep = max(1, int(n_high * cfg.phi))
        idx = high_cov.nonzero(as_tuple=False).squeeze(1)
        perm = torch.randperm(len(idx), device=device)[:n_keep]
        keep[idx] = False
        keep[idx[perm]] = True

    return keep


_FIRST_PPO_LOGGED = False


def _ppo_update(
    model: StablePacker,
    optimizer: AdamW,
    rollout: Rollout,
    cfg: TrainerConfig,
    ent_coeff: float,
    device: torch.device,
) -> dict[str, float]:
    global _FIRST_PPO_LOGGED
    N = len(rollout.actions)
    indices = list(range(N))
    metrics: dict[str, list] = {
        "policy_loss": [], "value_loss": [], "entropy": [], "kl": [],
        "clip_frac": [], "drift_mask_frac": [],
    }

    # Normalise advantages
    adv = rollout.advantages.to(device)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    if not _FIRST_PPO_LOGGED:
        _diag(f"_ppo_update: N={N}, batch_size={cfg.batch_size}, n_epochs={cfg.n_epochs}")

    for _ in range(cfg.n_epochs):
        random.shuffle(indices)
        for start in range(0, N, cfg.batch_size):
            batch_idx = indices[start : start + cfg.batch_size]
            if len(batch_idx) < 2:
                continue

            obs_batch = _stack_obs([rollout.obs[i] for i in batch_idx], device)
            actions_b = rollout.actions[batch_idx].to(device)
            log_probs_old_b = rollout.log_probs_old[batch_idx].to(device)
            returns_b = rollout.returns[batch_idx].to(device)
            adv_b = adv[batch_idx]
            step_idx_b = rollout.step_indices[batch_idx].to(device)

            # Single forward pass — returns everything PPO + Policy Drifting need
            log_probs_b, entropy_b, values, log_probs_all = (
                model.get_log_prob_and_value(obs_batch, actions_b)
            )

            # Policy Drifting mask
            drift_mask = _policy_drifting_mask(log_probs_all, adv_b, cfg, device)

            ratio = (log_probs_b - log_probs_old_b).exp()
            clip_ratio = ratio.clamp(1 - cfg.clip_eps, 1 + cfg.clip_eps)
            raw_pg = torch.min(ratio * adv_b, clip_ratio * adv_b)

            # Zero gradient for masked-out (high-cov, non-selected) samples
            pg_loss = -(raw_pg * drift_mask.float()).mean()

            # First-step KL penalty
            is_first = step_idx_b <= cfg.first_step_horizon
            if is_first.any():
                kl = (log_probs_old_b - log_probs_b).mean()
                kl_penalty = cfg.beta * kl * is_first.float().mean()
                pg_loss = pg_loss + kl_penalty

            vf_loss = F.mse_loss(values, returns_b)
            loss = pg_loss + cfg.vf_coeff * vf_loss - ent_coeff * entropy_b.mean()

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()

            clip_frac = ((ratio - 1.0).abs() > cfg.clip_eps).float().mean().item()
            metrics["policy_loss"].append(pg_loss.item())
            metrics["value_loss"].append(vf_loss.item())
            metrics["entropy"].append(entropy_b.mean().item())
            metrics["kl"].append((log_probs_old_b - log_probs_b).mean().item())
            metrics["clip_frac"].append(clip_frac)
            metrics["drift_mask_frac"].append(drift_mask.float().mean().item())

    # Explained variance over the full rollout (not per-minibatch)
    with torch.no_grad():
        ret = rollout.returns.to(device)
        val = rollout.values.to(device)
        var_ret = ret.var()
        ev = (1.0 - (ret - val).var() / (var_ret + 1e-8)).item()

    if not _FIRST_PPO_LOGGED:
        _diag(f"_ppo_update: first PPO update complete")
        _FIRST_PPO_LOGGED = True

    result = {k: float(np.mean(v)) for k, v in metrics.items()}
    result["explained_variance"] = ev
    return result


def train(cfg: TrainerConfig) -> None:
    _diag("train() entered")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)

    if cfg.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(cfg.device)
    _diag(f"device selected: {device}")
    if device.type == "cuda":
        _diag(f"cuda: {torch.cuda.get_device_name(device)} | torch={torch.__version__} cuda_version={torch.version.cuda}")

    log_dir = Path(cfg.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    tb_dir = log_dir / "tb"
    writer = SummaryWriter(str(tb_dir))
    log.info("Logging to %s | device=%s", log_dir, device)

    _diag("creating StablePacker model...")
    model = StablePacker(
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_blocks=cfg.n_blocks,
        ffn_dim=cfg.ffn_dim,
        dropout=cfg.dropout,
    )
    _diag(f"model created on cpu, params={model.param_count():,}; moving to {device}...")
    t_to_dev = time.time()
    model = model.to(device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    _diag(f"model.to({device}) done in {time.time()-t_to_dev:.1f}s")
    log.info("Model params: %s", f"{model.param_count():,}")

    optimizer = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    total_updates = (cfg.total_steps // (cfg.rollout_steps * cfg.n_envs)) * cfg.n_epochs
    scheduler = CosineAnnealingLR(optimizer, T_max=total_updates, eta_min=cfg.lr_min)
    _diag("optimizer + scheduler ready")

    global_steps = 0
    update_count = 0

    if cfg.resume:
        _diag(f"loading resume checkpoint: {cfg.resume}")
        ckpt = torch.load(cfg.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scheduler_state" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        global_steps = int(ckpt.get("global_steps", 0))
        steps_per_rollout = cfg.rollout_steps * cfg.n_envs
        update_count = (global_steps // steps_per_rollout) * cfg.n_epochs
        log.info("Resumed from %s at step %d", cfg.resume, global_steps)
        _diag(f"resumed at step {global_steps}")

    _diag(f"creating VecEnv with {cfg.n_envs} envs...")
    t_vec = time.time()
    vec_env = VecEnv(cfg.env, cfg.n_envs, seed=cfg.seed)
    _diag(f"VecEnv created in {time.time()-t_vec:.1f}s; resetting...")
    t_reset = time.time()
    vec_env.reset()
    _diag(f"vec_env.reset() done in {time.time()-t_reset:.1f}s")

    # ---- GPU warmup: bounded, visible kernel selection ----
    _diag("GPU warmup: stacking obs and running 3 dummy forwards...")
    t_warm = time.time()
    with torch.no_grad():
        warmup_obs = _stack_obs(vec_env.current_obs, device)
        _diag(f"warmup obs stacked at {time.time()-t_warm:.1f}s")
        for i in range(3):
            _lp, _v = model(warmup_obs)
            if device.type == "cuda":
                torch.cuda.synchronize()
            _diag(f"warmup forward {i+1}/3 done at {time.time()-t_warm:.1f}s")
        # Also warm up backward (kernel selection for grads)
    warmup_obs2 = _stack_obs(vec_env.current_obs, device)
    _lp, _v = model(warmup_obs2)
    fake_loss = _lp.sum() + _v.sum()
    fake_loss.backward()
    optimizer.zero_grad()
    if device.type == "cuda":
        torch.cuda.synchronize()
    _diag(f"warmup backward done at {time.time()-t_warm:.1f}s; total warmup={time.time()-t_warm:.1f}s")

    # next checkpoint boundary after the resume point
    next_ckpt = ((global_steps // cfg.checkpoint_every) + 1) * cfg.checkpoint_every
    # Rolling buffers for episode-level stats (last 100 completed episodes)
    ep_returns: list[float] = []
    ep_lengths: list[float] = []
    ep_densities: list[float] = []
    t0 = time.time()

    _diag(f"entering training loop; total_steps={cfg.total_steps:,} steps_per_rollout={cfg.rollout_steps * cfg.n_envs:,}")
    while global_steps < cfg.total_steps:
        # Diagnostic prints for the first 3 rollouts only (after that, periodic in log.info)
        verbose_iter = update_count < 3
        if verbose_iter:
            _diag(f"rollout {update_count}: collecting...")
        t_roll = time.time()
        rollout = _collect_rollout(model, vec_env, cfg, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        if verbose_iter:
            _diag(f"rollout {update_count}: collected in {time.time()-t_roll:.1f}s")
        global_steps += cfg.rollout_steps * cfg.n_envs

        ent_coeff = cfg.ent_coeff_start + (cfg.ent_coeff_end - cfg.ent_coeff_start) * (
            global_steps / cfg.total_steps
        )

        if verbose_iter:
            _diag(f"rollout {update_count}: starting PPO update...")
        t_upd = time.time()
        metrics = _ppo_update(model, optimizer, rollout, cfg, ent_coeff, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        if verbose_iter:
            _diag(f"rollout {update_count}: PPO update done in {time.time()-t_upd:.1f}s")
        scheduler.step()
        update_count += 1

        # Collect completed episode stats tracked by VecEnv
        for ep in vec_env.ep_stats.drain():
            ep_returns.append(ep["return"])
            ep_lengths.append(ep["length"])
            if not np.isnan(ep["density"]):
                ep_densities.append(ep["density"])
        # Keep only the last 200 to avoid unbounded growth
        ep_returns = ep_returns[-200:]
        ep_lengths = ep_lengths[-200:]
        ep_densities = ep_densities[-200:]

        # Logging — every update (all scalars every rollout is fine for TB)
        elapsed = time.time() - t0
        fps = global_steps / elapsed
        lr_now = scheduler.get_last_lr()[0]

        writer.add_scalar("train/policy_loss", metrics["policy_loss"], global_steps)
        writer.add_scalar("train/value_loss", metrics["value_loss"], global_steps)
        writer.add_scalar("train/entropy", metrics["entropy"], global_steps)
        writer.add_scalar("train/kl", metrics["kl"], global_steps)
        writer.add_scalar("train/clip_frac", metrics["clip_frac"], global_steps)
        writer.add_scalar("train/explained_variance", metrics["explained_variance"], global_steps)
        writer.add_scalar("train/drift_mask_frac", metrics["drift_mask_frac"], global_steps)
        writer.add_scalar("train/ent_coeff", ent_coeff, global_steps)
        writer.add_scalar("train/lr", lr_now, global_steps)
        writer.add_scalar("time/fps", fps, global_steps)
        writer.add_scalar("time/updates", update_count, global_steps)

        if ep_returns:
            writer.add_scalar("rollout/ep_rew_mean", np.mean(ep_returns[-100:]), global_steps)
        if ep_lengths:
            writer.add_scalar("rollout/ep_len_mean", np.mean(ep_lengths[-100:]), global_steps)
        if ep_densities:
            writer.add_scalar("rollout/ep_density_mean", np.mean(ep_densities[-100:]), global_steps)
            writer.add_scalar("rollout/ep_density_max", np.max(ep_densities[-100:]), global_steps)

        if update_count % 10 == 0:
            log.info(
                "step=%d fps=%.0f policy_loss=%.4f val_loss=%.4f entropy=%.4f "
                "ev=%.3f density=%.3f drift_frac=%.2f lr=%.2e",
                global_steps, fps,
                metrics["policy_loss"], metrics["value_loss"], metrics["entropy"],
                metrics["explained_variance"],
                np.mean(ep_densities[-100:]) if ep_densities else float("nan"),
                metrics["drift_mask_frac"],
                lr_now,
            )

        # Checkpointing
        if global_steps >= next_ckpt:
            ckpt_path = log_dir / f"ppo_ckpt_{global_steps}_steps.pt"
            torch.save({
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "global_steps": global_steps,
                "cfg": cfg,
            }, ckpt_path)
            log.info("Checkpoint saved: %s", ckpt_path)
            next_ckpt += cfg.checkpoint_every

    # Final checkpoint
    final_path = log_dir / "ppo_final.pt"
    torch.save({
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "global_steps": global_steps,
        "cfg": cfg,
    }, final_path)
    log.info("Training complete. Final checkpoint: %s", final_path)
    writer.close()
