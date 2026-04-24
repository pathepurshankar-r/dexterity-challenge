"""Entry point for O4M-SP training.

Usage:
    uv run python -m src.run.train_o4m --config configs/o4m_B.yaml
    uv run python -m src.run.train_o4m --config configs/o4m_B.yaml --resume checkpoints/o4m/exp_B/ppo_ckpt_2000000_steps.pt
    uv run python -m src.run.train_o4m --config configs/o4m_B.yaml --no-wandb
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import torch
import yaml

from src.rl.environment import EnvConfig
from src.rl.rewards import RewardConfig
from src.rl.trainer import TrainerConfig, train

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def _load_config(path: str) -> TrainerConfig:
    cfg_dict = yaml.safe_load(Path(path).read_text())

    reward_d = cfg_dict.get("reward", {})
    env_d = cfg_dict.get("env", {})
    ppo_d = cfg_dict.get("ppo", {})
    model_d = cfg_dict.get("model", {})
    opt_d = cfg_dict.get("optimizer", {})
    drift_d = cfg_dict.get("policy_drifting", {})

    reward_cfg = RewardConfig(**reward_d)
    env_cfg = EnvConfig(reward=reward_cfg, **{k: v for k, v in env_d.items()})

    cfg = TrainerConfig(
        env=env_cfg,
        total_steps=ppo_d.get("total_steps", 15_000_000),
        rollout_steps=ppo_d.get("rollout_steps", 2048),
        n_envs=ppo_d.get("n_envs", 16),
        n_epochs=ppo_d.get("n_epochs", 4),
        batch_size=ppo_d.get("batch_size", 256),
        clip_eps=ppo_d.get("clip_eps", 0.2),
        gamma=ppo_d.get("gamma", 0.99),
        gae_lambda=ppo_d.get("gae_lambda", 0.95),
        vf_coeff=ppo_d.get("vf_coeff", 0.5),
        ent_coeff_start=ppo_d.get("ent_coeff_start", 0.01),
        ent_coeff_end=ppo_d.get("ent_coeff_end", 0.001),
        max_grad_norm=ppo_d.get("max_grad_norm", 0.5),
        drift_threshold=drift_d.get("drift_threshold", 0.1),
        phi=drift_d.get("phi", 0.2),
        beta=drift_d.get("beta", 0.05),
        first_step_horizon=drift_d.get("first_step_horizon", 10),
        d_model=model_d.get("d_model", 256),
        n_heads=model_d.get("n_heads", 8),
        n_blocks=model_d.get("n_blocks", 8),
        ffn_dim=model_d.get("ffn_dim", 512),
        dropout=model_d.get("dropout", 0.1),
        lr=opt_d.get("lr", 1e-4),
        lr_min=opt_d.get("lr_min", 1e-6),
        weight_decay=opt_d.get("weight_decay", 1e-4),
        log_dir=cfg_dict.get("log_dir", "checkpoints/o4m"),
        checkpoint_every=cfg_dict.get("checkpoint_every", 2_000_000),
        seed=cfg_dict.get("seed", 42),
    )
    return cfg


def _apply_resume(cfg: TrainerConfig, resume_path: str) -> TrainerConfig:
    ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
    log.info("Resuming from %s (step=%d)", resume_path, ckpt.get("global_steps", 0))
    # Patch total_steps to reflect remaining work, or just return cfg unchanged
    # and let the trainer handle it (it skips past the checkpoint step).
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Train O4M-SP packing policy")
    parser.add_argument("--config", required=True, help="Path to o4m_*.yaml config")
    parser.add_argument("--resume", default=None, help="Path to checkpoint .pt to resume from")
    parser.add_argument("--no-wandb", action="store_true", help="Disable W&B (always off on cluster)")
    parser.add_argument("--device", default=None, help="Override device (cuda/cpu/auto)")
    parser.add_argument("--n-envs", type=int, default=None, help="Override n_envs")
    parser.add_argument("--total-steps", type=int, default=None, help="Override total_steps")
    args = parser.parse_args()

    cfg = _load_config(args.config)

    if args.device:
        cfg.device = args.device
    if args.n_envs:
        cfg.n_envs = args.n_envs
    if args.total_steps:
        cfg.total_steps = args.total_steps

    log.info("Config: %s", args.config)
    log.info("log_dir: %s", cfg.log_dir)
    log.info("total_steps: %d  n_envs: %d  rollout_steps: %d", cfg.total_steps, cfg.n_envs, cfg.rollout_steps)

    # Cluster: W&B is disabled via --no-wandb; TB events are canonical
    if args.no_wandb:
        os.environ["WANDB_MODE"] = "disabled"

    train(cfg)


if __name__ == "__main__":
    main()
