"""Phase 6g — collect (obs, action_idx) trajectories from DBLF for BC warm-start.

Runs the Phase-4 DBLF agent in the local sim with our Gymnasium env
(6-orientation mode). For every placement, records the env observation
dict and the flat action index that matches DBLF's chosen (EP, orientation).

Output: ``data/bc_dataset.npz`` — a compressed arrays bundle with:
  * ``heightmap``  — (N, 1, 100, 130) float32
  * ``current_box_dims`` — (N, 6, 3) float32
  * ``ems_list``   — (N, 80, 6) float32
  * ``action_mask``— (N, 80, 6) int8
  * ``scalars``    — (N, 3) float32, stacked (density, max_x_norm, remaining_norm)
  * ``actions``    — (N,) int64

The ``skip_rate`` metric (pairs skipped because DBLF's chosen placement
wasn't in the env's top-80 EMS) is printed and written to
``results/phase6g_bc_collection.json``.

Gate (plan): skip_rate < 0.20 AND total pairs ≥ 8000.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.heuristic.agent import ExtremePointsDBLFAgent
from src.rl.gopt_adapter.box_sampler import EmpiricalBoxSampler
from src.rl.gopt_adapter.env import DexterityPackingEnv, EnvConfig


def _closest_action_in_mask(env, obs, target_aabb, target_orient_idx) -> int | None:
    """Find the flat action index whose candidate has ``aabb == target_aabb`` and
    matches ``target_orient_idx``, if exposed in the mask. Return ``None`` if
    DBLF's choice isn't among the env's top-80 candidates (skip case)."""
    mask = obs["action_mask"]
    for ems_idx, cand in enumerate(env._last_candidates):
        if abs(cand.aabb[2] - target_aabb[2]) > 1e-9:
            continue
        if abs(cand.aabb[0] - target_aabb[0]) > 1e-9:
            continue
        if abs(cand.aabb[1] - target_aabb[1]) > 1e-9:
            continue
        # Found matching EMS; check orientation
        for ori_idx in range(env.n_ori):
            if env.orientations[ori_idx] is cand.orientation and mask[ems_idx, ori_idx]:
                return ems_idx * env.n_ori + ori_idx
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=10000)
    ap.add_argument("--sequence-length", type=int, default=120)
    ap.add_argument("--out", type=Path, default=Path("data/bc_dataset.npz"))
    ap.add_argument("--summary", type=Path, default=Path("results/phase6g_bc_collection.json"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    # Prefer empirical distribution if available.
    try:
        sampler = EmpiricalBoxSampler.from_jsonl()
        sampler_source = f"empirical ({len(sampler)} unique boxes)"
    except FileNotFoundError:
        sampler = EmpiricalBoxSampler.fallback_uniform(n=5000, seed=args.seed)
        sampler_source = "fallback_uniform(5000) — scrape not yet complete"
    print(f"[bc] sampler: {sampler_source}")

    env = DexterityPackingEnv(
        sampler,
        EnvConfig(sequence_length=args.sequence_length),
        use_6_orientations=True,
    )
    dblf = ExtremePointsDBLFAgent()

    buf_hm, buf_box, buf_ems, buf_mask, buf_scalar, buf_action = [], [], [], [], [], []
    total_pairs = 0
    skipped = 0
    game_idx = 0
    while total_pairs < args.pairs:
        obs, _ = env.reset(seed=args.seed + game_idx)
        game_idx += 1
        for step_i in range(args.sequence_length):
            current_box = env.box_queue[env.current_idx] if env.current_idx < len(env.box_queue) else None
            if current_box is None:
                break
            # DBLF picks a candidate from OUR EP set (which matches env's before cap).
            decision = dblf(current_box, None, env.state)
            if decision is None:
                break
            pos, quat = decision
            # The candidate matching DBLF's pick: find by (position, quat) in env._last_candidates.
            target = None
            for c in env._last_candidates:
                if (
                    abs(c.position[0] - pos[0]) < 1e-9
                    and abs(c.position[1] - pos[1]) < 1e-9
                    and abs(c.position[2] - pos[2]) < 1e-9
                    and list(c.orientation.quaternion) == list(quat)
                ):
                    target = c
                    break

            if target is None:
                skipped += 1
                # Step the env anyway, using a random valid action, to keep it
                # moving — we don't add a BC pair for this step.
                mask = obs["action_mask"]
                valid = [
                    e * env.n_ori + o
                    for e in range(mask.shape[0])
                    for o in range(mask.shape[1])
                    if mask[e, o]
                ]
                if not valid:
                    break
                action = valid[0]
                obs, _, terminated, truncated, _ = env.step(action)
                if terminated or truncated:
                    break
                continue

            # Translate to flat action index.
            ems_idx = env._last_candidates.index(target)
            ori_idx = next(
                i for i, o in enumerate(env.orientations) if o is target.orientation
            )
            mask = obs["action_mask"]
            if not mask[ems_idx, ori_idx]:
                skipped += 1
                obs, _, terminated, truncated, _ = env.step(ems_idx * env.n_ori + ori_idx)
                if terminated or truncated:
                    break
                continue

            action = ems_idx * env.n_ori + ori_idx

            # Capture obs + action for BC.
            buf_hm.append(obs["heightmap"].copy())
            buf_box.append(obs["current_box_dims"].copy())
            buf_ems.append(obs["ems_list"].copy())
            buf_mask.append(obs["action_mask"].copy())
            buf_scalar.append(
                np.array([
                    obs["current_density"][0],
                    obs["max_x_normalized"][0],
                    obs["boxes_remaining_normalized"][0],
                ], dtype=np.float32)
            )
            buf_action.append(action)
            total_pairs += 1

            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated or total_pairs >= args.pairs:
                break

        if total_pairs % 1000 < env.config.sequence_length and total_pairs > 0:
            print(f"  [bc] {total_pairs} pairs, {skipped} skipped  ({game_idx} games)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        heightmap=np.stack(buf_hm),
        current_box_dims=np.stack(buf_box),
        ems_list=np.stack(buf_ems),
        action_mask=np.stack(buf_mask),
        scalars=np.stack(buf_scalar),
        actions=np.asarray(buf_action, dtype=np.int64),
    )
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    skip_rate = skipped / max(1, skipped + total_pairs)
    summary = {
        "phase": "6g",
        "total_pairs": total_pairs,
        "skipped": skipped,
        "skip_rate": skip_rate,
        "games_played": game_idx,
        "sampler": sampler_source,
        "sequence_length": args.sequence_length,
        "gate_skip_rate_max": 0.20,
        "gate_pairs_min": 8000,
        "gate_passes": skip_rate < 0.20 and total_pairs >= 8000,
    }
    args.summary.write_text(json.dumps(summary, indent=2))
    print(f"\n[bc] done. pairs={total_pairs}  skipped={skipped}  skip_rate={skip_rate:.2%}  "
          f"games={game_idx}  gate={'✅' if summary['gate_passes'] else '❌'}")
    print(f"[bc] wrote {args.out} and {args.summary}")


if __name__ == "__main__":
    main()
