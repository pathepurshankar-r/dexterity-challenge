"""Phase 7 (+8) trainer — MaskablePPO over DexterityPackingEnv.

Same script runs local sanity and cluster production. Controlled entirely
via ``configs/rl.yaml`` (local) or ``configs/rl_cluster.yaml`` (Explorer):

* ``total_timesteps`` — 50k for the Phase-7a local smoke, 40M for cluster.
* ``num_envs`` — 4 locally, 16 – 32 on cluster.
* ``reward.formulation`` — A/B arm (``density_delta`` vs
  ``density_delta_with_maxx_shaping``).
* ``warmstart_checkpoint`` — path to the BC checkpoint from Phase 6g.

Logs to Weights & Biases when ``wandb.enabled`` is true (online on laptop,
offline on the compute node with a ``wandb sync`` post-job).

Example:
    uv run python -m src.rl.gopt_adapter.train \\
        --config configs/rl.yaml --total-steps 50000 --num-envs 4

    uv run python -m src.rl.gopt_adapter.train \\
        --config configs/rl_cluster.yaml \\
        --warmstart checkpoints/bc_warmstart.pt
"""
from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from gymnasium.wrappers import TimeLimit
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from src.rl.gopt_adapter.box_sampler import EmpiricalBoxSampler
from src.rl.gopt_adapter.env import DexterityPackingEnv, EnvConfig
from src.rl.gopt_adapter.reward import RewardConfig


def _mask_fn(env) -> np.ndarray:
    return env.action_masks()


def make_env(
    sampler: EmpiricalBoxSampler,
    seq_len: int,
    use_6_ori: bool,
    reward_cfg: RewardConfig,
    seed: int,
    mask_enforces_stability: bool = False,
    mask_support_min: float = 0.85,
    mask_overhang_max: float = 0.15,
) -> Any:
    def _thunk() -> Any:
        env = DexterityPackingEnv(
            sampler=sampler,
            config=EnvConfig(
                sequence_length=seq_len,
                mask_enforces_stability=mask_enforces_stability,
                mask_support_min=mask_support_min,
                mask_overhang_max=mask_overhang_max,
            ),
            reward_config=reward_cfg,
            use_6_orientations=use_6_ori,
        )
        env = ActionMasker(env, _mask_fn)
        env = TimeLimit(env, max_episode_steps=seq_len + 10)
        env = Monitor(env)
        env.reset(seed=seed)
        return env

    return _thunk


class DensityLoggingCallback(BaseCallback):
    """Logs per-episode density and max_x to W&B and stdout."""

    def __init__(self, log_every: int = 1, use_wandb: bool = False):
        super().__init__()
        self.log_every = log_every
        self.use_wandb = use_wandb
        self._ep_densities: list[float] = []
        self._ep_max_xs: list[float] = []
        self._ep_terminations: list[str] = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos") or []
        for info in infos:
            if not info or "episode" not in info:
                continue
            # Episode finished — extract density + max_x from the env's last info
            density = info.get("density")
            max_x = info.get("max_x")
            if density is None:
                continue
            self._ep_densities.append(float(density))
            self._ep_max_xs.append(float(max_x or 0.0))

            if self.use_wandb:
                import wandb
                wandb.log({
                    "train/episode_density": density,
                    "train/episode_max_x": max_x,
                    "train/episode_reward": info["episode"]["r"],
                    "train/episode_length": info["episode"]["l"],
                    "train/total_timesteps": self.num_timesteps,
                })
        # Also log aggregates every N rollouts
        if len(self._ep_densities) >= 20 and self.num_timesteps % 2048 == 0:
            recent = self._ep_densities[-20:]
            mean_d = float(np.mean(recent))
            if self.use_wandb:
                import wandb
                wandb.log({
                    "train/density_mean_20ep": mean_d,
                    "train/total_timesteps": self.num_timesteps,
                })
            print(f"    [t={self.num_timesteps:>9}] density mean(last 20 ep) = {mean_d:.4f}")
        return True


def _load_sampler() -> EmpiricalBoxSampler:
    try:
        return EmpiricalBoxSampler.from_jsonl()
    except FileNotFoundError:
        print("[train] WARNING: data/box_distribution.jsonl not found — using fallback uniform")
        return EmpiricalBoxSampler.fallback_uniform(n=2000)


def _load_warmstart_into_policy(model: MaskablePPO, ckpt_path: Path) -> None:
    """Best-effort: transfer overlapping weight tensors from the BC checkpoint
    into MaskablePPO's actor network. Not all shapes match; mismatched tensors
    are left at MaskablePPO's random init. The main gain is the CNN feature
    extractor, which does match."""
    bc_state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    target = model.policy.state_dict()
    transferred = 0
    skipped = 0
    for k, v in bc_state.items():
        tk = f"features_extractor.{k}"  # sb3 conv prefix
        if tk in target and target[tk].shape == v.shape:
            target[tk] = v
            transferred += 1
        else:
            skipped += 1
    model.policy.load_state_dict(target, strict=False)
    print(f"[warmstart] transferred {transferred} tensors from {ckpt_path}, skipped {skipped}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/rl.yaml"))
    ap.add_argument("--total-steps", type=int, default=None,
                    help="override total_timesteps from config")
    ap.add_argument("--num-envs", type=int, default=None)
    ap.add_argument("--seq-len", type=int, default=300,
                    help="box-sequence length per episode")
    ap.add_argument("--warmstart", type=Path, default=None,
                    help="path to BC checkpoint (.pt) to warm-start policy weights only")
    ap.add_argument("--resume", type=Path, default=None,
                    help="path to sb3 checkpoint (.zip) to FULL resume "
                         "(policy + optimiser + LR schedule + step counter)")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--no-6ori", action="store_true",
                    help="use 2-orientation env (GOPT native). Default = 6.")
    ap.add_argument("--reward", default="density_delta",
                    choices=["density_delta", "density_delta_with_maxx_shaping"])
    ap.add_argument("--lam-maxx-bonus", type=float, default=0.001)
    ap.add_argument("--checkpoint-every", type=int, default=100_000)
    ap.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/ppo"))
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg: dict[str, Any] = {}
    if args.config.exists():
        cfg = yaml.safe_load(args.config.read_text()) or {}

    total_steps = args.total_steps or cfg.get("total_timesteps", 50_000)
    num_envs = args.num_envs or cfg.get("num_envs", 4)
    use_6_ori = not args.no_6ori
    reward_cfg = RewardConfig(
        formulation=args.reward,
        lam_maxx_bonus=args.lam_maxx_bonus,
    )

    # Deterministic seeding
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    sampler = _load_sampler()
    print(f"[train] sampler = {sampler.name}")

    mask_enforces = bool(cfg.get("mask_enforces_stability", False))
    mask_support_min = float(cfg.get("mask_support_min", 0.85))
    mask_overhang_max = float(cfg.get("mask_overhang_max", 0.15))
    if mask_enforces:
        print(
            f"[train] stability-aware mask ON (support_min={mask_support_min}, "
            f"overhang_max={mask_overhang_max})"
        )
    env_fns = [
        make_env(
            sampler, args.seq_len, use_6_ori, reward_cfg, args.seed + i,
            mask_enforces_stability=mask_enforces,
            mask_support_min=mask_support_min,
            mask_overhang_max=mask_overhang_max,
        )
        for i in range(num_envs)
    ]
    vec_env = DummyVecEnv(env_fns) if num_envs <= 2 else SubprocVecEnv(env_fns)

    # W&B — robust: try online first (short timeout), fall back to offline on
    # any network/auth failure so the training never crashes in wandb.init.
    use_wandb = not args.no_wandb
    if use_wandb:
        import wandb
        run_name = args.run_name or f"ppo-{args.reward}-{total_steps}-{int(time.time())}"
        config_payload = {
            "total_steps": total_steps, "num_envs": num_envs,
            "seq_len": args.seq_len, "use_6_ori": use_6_ori,
            "reward": args.reward, "lam_maxx_bonus": args.lam_maxx_bonus,
            "warmstart": str(args.warmstart) if args.warmstart else None,
            "git_sha": subprocess.getoutput("git rev-parse HEAD").strip()[:12],
        }
        want_mode = os.environ.get("WANDB_MODE", "offline")  # default offline on cluster
        try:
            wandb.init(
                project=os.environ.get("WANDB_PROJECT", "dexterity-gopt"),
                entity=os.environ.get("WANDB_ENTITY") or None,
                name=run_name,
                mode=want_mode,
                config=config_payload,
                settings=wandb.Settings(init_timeout=30),
            )
            print(f"[train] W&B initialised (mode={want_mode}, run={run_name})")
        except Exception as exc:
            print(f"[train] W&B init failed in mode={want_mode} ({exc!r}); falling back to offline")
            try:
                wandb.init(
                    project=os.environ.get("WANDB_PROJECT", "dexterity-gopt"),
                    entity=os.environ.get("WANDB_ENTITY") or None,
                    name=run_name,
                    mode="offline",
                    config=config_payload,
                    settings=wandb.Settings(init_timeout=30),
                )
                print(f"[train] W&B offline init OK (run={run_name})")
            except Exception as exc2:
                print(f"[train] W&B offline init also failed ({exc2!r}); training without W&B")
                use_wandb = False
    else:
        print("[train] W&B disabled (--no-wandb)")

    # --resume takes a full sb3 .zip and restores optimiser + scheduler + step counter
    resume_mode = args.resume is not None and args.resume.exists()
    if resume_mode:
        print(f"[resume] loading full sb3 checkpoint from {args.resume}")
        model = MaskablePPO.load(str(args.resume), env=vec_env, device="auto")
        # sb3 learn() with reset_num_timesteps=False will continue the counter
        # from the loaded state; we pass total_timesteps as the DELTA to run.
        already = model.num_timesteps
        print(f"[resume] checkpoint was at {already} steps; will run another "
              f"{total_steps} for a final total of {already + total_steps}")
    else:
        model = MaskablePPO(
            "MultiInputPolicy",
            vec_env,
            learning_rate=cfg.get("learning_rate", 3e-4),
            n_steps=cfg.get("n_steps", 2048),
            batch_size=cfg.get("batch_size", 64),
            n_epochs=cfg.get("n_epochs", 8),
            gamma=cfg.get("gamma", 0.99),
            gae_lambda=cfg.get("gae_lambda", 0.95),
            clip_range=cfg.get("clip_range", 0.2),
            ent_coef=cfg.get("ent_coef", 0.01),
            vf_coef=cfg.get("vf_coef", 0.5),
            max_grad_norm=cfg.get("max_grad_norm", 0.5),
            policy_kwargs={"net_arch": cfg.get("net_arch", [128, 128])},
            verbose=1,
            seed=args.seed,
            tensorboard_log=str(args.checkpoint_dir / "tb"),
        )
        if args.warmstart is not None and args.warmstart.exists():
            _load_warmstart_into_policy(model, args.warmstart)

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    # Periodic checkpoints so an 8 h wall cut-off still leaves artefacts.
    # save_freq is in **per-env** steps (sb3's unit); divide by num_envs.
    ckpt_every_per_env = max(1, args.checkpoint_every // max(1, num_envs))
    ckpt_cb = CheckpointCallback(
        save_freq=ckpt_every_per_env,
        save_path=str(args.checkpoint_dir),
        name_prefix="ppo_ckpt",
        save_replay_buffer=False,
        save_vecnormalize=False,
    )
    callbacks = CallbackList([DensityLoggingCallback(use_wandb=use_wandb), ckpt_cb])

    t0 = time.perf_counter()
    model.learn(
        total_timesteps=total_steps,
        callback=callbacks,
        progress_bar=True,
        reset_num_timesteps=not resume_mode,
    )
    wall = time.perf_counter() - t0
    print(f"[train] done. wall {wall:.0f}s = {wall/60:.1f} min.")

    save_path = args.checkpoint_dir / f"ppo_final_{total_steps}.zip"
    model.save(str(save_path))
    print(f"[train] saved {save_path}")

    if use_wandb:
        import wandb
        wandb.log({"train/final_wall_time_s": wall, "train/total_timesteps": total_steps})
        artifact = wandb.Artifact(f"ppo_ckpt_{total_steps}", type="checkpoint")
        artifact.add_file(str(save_path))
        wandb.log_artifact(artifact)
        wandb.finish()


if __name__ == "__main__":
    main()
