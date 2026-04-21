"""Phase-8 per-checkpoint evaluation — sim episodes + optional dev-mode canary.

Given a MaskablePPO checkpoint (``.zip``), run N sim episodes and optionally
K live dev-mode API games; report mean / median / IQM density + unstable
rate to stdout and ``results/<ckpt_stem>_eval.json``.

Usage (from a cluster head node, after training):
    python scripts/explorer/eval_checkpoint.py \\
        --ckpt checkpoints/ppo/ppo_final_20000000.zip \\
        --sim-episodes 100 --dev-canary 2
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.rl.gopt_adapter.box_sampler import EmpiricalBoxSampler
from src.rl.gopt_adapter.env import DexterityPackingEnv, EnvConfig


def _mask_fn(env) -> np.ndarray:
    return env.action_masks()


def sim_eval(model: MaskablePPO, n_episodes: int, seq_len: int = 300) -> dict:
    sampler = EmpiricalBoxSampler.from_jsonl()
    env = DexterityPackingEnv(
        sampler, EnvConfig(sequence_length=seq_len), use_6_orientations=True,
    )
    env = ActionMasker(env, _mask_fn)
    densities: list[float] = []
    terminations: dict[str, int] = {}
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=ep + 10_000)
        done = False
        info: dict = {}
        while not done:
            action, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
            obs, r, terminated, truncated, info = env.step(int(action))
            done = terminated or truncated
        densities.append(float(info.get("density", obs["current_density"][0])))
        term = "ok" if not info.get("invalid_action") else "invalid_action"
        terminations[term] = terminations.get(term, 0) + 1
    return {
        "n": n_episodes,
        "mean": float(np.mean(densities)),
        "median": float(np.median(densities)),
        "stdev": float(np.std(densities)),
        "min": float(np.min(densities)),
        "max": float(np.max(densities)),
        "iqm": _iqm(densities),
        "terminations": terminations,
    }


def _iqm(values: list[float]) -> float:
    if not values:
        return 0.0
    sv = sorted(values)
    n = len(sv)
    k = n // 4
    middle = sv[k: n - k] if n - 2 * k > 0 else sv
    return float(statistics.mean(middle))


def dev_canary(model: MaskablePPO, n_games: int) -> dict:
    """Run N dev-mode games against the live API, using the trained policy.
    Free (dev mode is unlimited); catches sim-to-real drift early."""
    from src.api.client import DexterityClient
    from src.rl.gopt_adapter.env import DexterityPackingEnv, EnvConfig
    # Reuse evaluate.py's runner indirectly via a mini wrapper
    from src.run.play_heuristic import _state_from_placed_boxes
    # NOTE: this is a light wrapper; the full RL agent wiring (with /stop
    # logic) lives in src/rl/gopt_adapter/agent.py (Phase 9). For Phase-8
    # canary we just take argmax over the policy at each step.
    client = DexterityClient.from_env()
    client.stop_all_in_progress()

    results: list[dict] = []
    for i in range(n_games):
        env = DexterityPackingEnv(
            EmpiricalBoxSampler.from_jsonl(),
            EnvConfig(sequence_length=300),
            use_6_orientations=True,
        )
        env = ActionMasker(env, _mask_fn)
        obs, _ = env.reset(seed=1_000_000 + i)

        start = client.start(mode="dev")
        gid = start["game_id"]
        current = start.get("current_box")
        placed_boxes: list[dict] = []
        density = 0.0
        placed = 0

        while current is not None:
            sim_state = _state_from_placed_boxes(placed_boxes)
            # Rebuild env's internal state from the live API state, then let
            # the policy pick an action. This is a best-effort reconstruction;
            # the proper agent for compete lives in Phase 9a.
            env.unwrapped.state = sim_state
            env.unwrapped.box_queue[env.unwrapped.current_idx] = current
            env.unwrapped._last_candidates = env.unwrapped._gen_and_cap(current["dimensions"])
            next_obs = env.unwrapped._build_obs()
            mask = env.unwrapped.action_masks()
            if not mask.any():
                client.stop(gid)
                break
            action, _ = model.predict(next_obs, action_masks=mask, deterministic=True)
            cand_idx, ori_idx = divmod(int(action), env.unwrapped.n_ori)
            if cand_idx >= len(env.unwrapped._last_candidates):
                client.stop(gid)
                break
            c = env.unwrapped._last_candidates[cand_idx]
            try:
                resp = client.place(gid, current["id"], list(c.position), list(c.orientation.quaternion))
            except Exception as e:
                print(f"  canary game {i}: API error {e}")
                break
            placed_boxes = resp.get("placed_boxes") or placed_boxes
            density = float(resp.get("density") or 0.0)
            placed += 1
            if resp.get("game_status") != "in_progress":
                break
            current = resp.get("current_box")
        results.append({"game_id": gid, "density": density, "placed": placed})
        print(f"  dev canary {i + 1}/{n_games}: {gid} density={density:.4f} placed={placed}")
    return {"games": results,
            "mean_density": float(np.mean([r["density"] for r in results])) if results else 0.0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--sim-episodes", type=int, default=100)
    ap.add_argument("--dev-canary", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    print(f"[eval] loading {args.ckpt}")
    model = MaskablePPO.load(str(args.ckpt))

    t0 = time.perf_counter()
    sim_result = sim_eval(model, args.sim_episodes)
    print(f"[eval] sim ({args.sim_episodes} eps): mean={sim_result['mean']:.4f}  "
          f"IQM={sim_result['iqm']:.4f}  median={sim_result['median']:.4f}  "
          f"wall={time.perf_counter() - t0:.0f}s")

    result: dict = {"checkpoint": str(args.ckpt), "sim": sim_result}
    if args.dev_canary > 0:
        print(f"[eval] dev canary × {args.dev_canary}")
        result["dev_canary"] = dev_canary(model, args.dev_canary)

    out_path = args.out or (Path("results") / f"{args.ckpt.stem}_eval.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    print(f"[eval] wrote {out_path}")


if __name__ == "__main__":
    main()
