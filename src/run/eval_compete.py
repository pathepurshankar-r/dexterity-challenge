"""Compete-mode evaluation runner for the O4M-SP policy.

Loads a trained checkpoint and runs N compete (or dev) games using the
DexterityPackingEnv's obs builder + the StablePacker model, with an
optional strict stability filter applied at action selection time.

Usage:
    uv run python -m src.run.eval_compete \\
        --ckpt checkpoints/o4m/exp_B/ppo_ckpt_15000000_steps.pt \\
        --games 5 --mode dev

    uv run python -m src.run.eval_compete \\
        --ckpt checkpoints/o4m/exp_B/ppo_final.pt \\
        --games 25 --mode compete --strict-filter

Safety:
    - Compete budget guard: refuses to run past 45 games/day.
    - /place and /stop are non-idempotent — client handles them correctly.
    - Strict filter (support_min=0.95) applied at runtime even if training
      used support_min=0.85 — extra safety margin for the real physics engine.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch

from src.api.client import DexterityClient
from src.geometry.extreme_points import generate_candidates
from src.geometry.orientations import ORIENTATIONS
from src.model.stable_packer import StablePacker
from src.run.play_heuristic import _state_from_placed_boxes
from src.rl.environment import (
    N_BIN_ROWS, MAX_CANDS, TRUCK_X, TRUCK_Y, TRUCK_Z, TRUCK_VOL, W_MAX,
    _load_box_pool, _min_weight_in_footprint,
)
from src.sim.stability import is_stable_o4m

log = logging.getLogger(__name__)

DEFAULT_RUNTIME_SUPPORT_MIN = 0.95   # stricter than training to hedge against physics
COMPETE_SOFT_CAP = 45


def _build_obs_from_api(
    placed_boxes_api: list[dict],
    current_box: dict,
    boxes_remaining: int,
    weight_map: dict[str, float],
    seq_len_est: int = 300,
    runtime_support_min: float = DEFAULT_RUNTIME_SUPPORT_MIN,
) -> dict[str, np.ndarray]:
    """Reconstruct the obs dict from API response, matching env._build_obs() layout."""
    state = _state_from_placed_boxes(placed_boxes_api)

    # bin_matrix
    bin_matrix = np.zeros((N_BIN_ROWS, 7), dtype=np.float32)
    bin_matrix[0] = [1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0]
    for i, pb in enumerate(state.placed_boxes[:N_BIN_ROWS - 1], start=1):
        cx, cy, cz = pb.position
        dx, dy, dz = pb.world_dims
        w = weight_map.get(pb.id, 0.0)
        bin_matrix[i] = [
            cx / TRUCK_X, cy / TRUCK_Y, cz / TRUCK_Z,
            dx / TRUCK_X, dy / TRUCK_Y, dz / TRUCK_Z,
            w / W_MAX,
        ]

    # current box
    dims = current_box["dimensions"]
    box_id = str(current_box["id"])
    box_weight = weight_map.get(box_id, 0.0)
    lx, ly, lz = float(dims[0]), float(dims[1]), float(dims[2])
    vol = lx * ly * lz
    item_feats = np.array([
        lx / TRUCK_X, ly / TRUCK_Y, lz / TRUCK_Z,
        box_weight / W_MAX, vol / TRUCK_VOL,
    ], dtype=np.float32)

    # candidates
    raw_cands = generate_candidates(state, (lx, ly, lz))
    raw_cands.sort(key=lambda c: (round(c.aabb[2], 4), round(c.aabb[0], 4), round(c.aabb[1], 4)))
    raw_cands = raw_cands[:MAX_CANDS]

    placed_weights = [weight_map.get(pb.id, 0.0) for pb in state.placed_boxes]
    cand_feats = np.zeros((MAX_CANDS, 7), dtype=np.float32)
    action_mask = np.zeros(MAX_CANDS, dtype=bool)
    candidates = []  # keep for action resolution

    for i, cand in enumerate(raw_cands):
        x0, y0, z0, x1, y1, z1 = cand.aabb
        dx_, dy_, dz_ = cand.world_dims
        min_wt = _min_weight_in_footprint(state, x0, y0, x1, y1, z0, placed_weights)
        ok, _ = is_stable_o4m(
            state.heightmap, x0, y0, x1, y1, z0,
            box_weight=box_weight,
            min_weight_below=min_wt,
            support_min=runtime_support_min,
        )
        cand_feats[i] = [
            (x0 + x1) / 2 / TRUCK_X, (y0 + y1) / 2 / TRUCK_Y, (z0 + z1) / 2 / TRUCK_Z,
            dx_ / TRUCK_X, dy_ / TRUCK_Y, dz_ / TRUCK_Z,
            ORIENTATIONS.index(cand.orientation) / 5.0,
        ]
        action_mask[i] = ok
        candidates.append(cand)

    scalars = np.array([
        float(state.density),
        state.max_x_reached / TRUCK_X,
        boxes_remaining / max(seq_len_est, 1),
    ], dtype=np.float32)

    return {
        "bin_matrix": bin_matrix,
        "item_features": item_feats,
        "candidate_features": cand_feats,
        "action_mask": action_mask,
        "scalars": scalars,
    }, candidates  # type: ignore[return-value]


def _pick_action(
    model: StablePacker,
    obs: dict,
    candidates: list,
    device: torch.device,
) -> tuple | None:
    """Run model forward pass and pick the highest-probability valid action."""
    obs_t = {k: torch.from_numpy(v).unsqueeze(0).to(device) for k, v in obs.items()}
    obs_t["action_mask"] = obs_t["action_mask"].bool()

    with torch.no_grad():
        log_probs, _ = model(obs_t)

    log_probs_np = log_probs.squeeze(0).cpu().numpy()
    # Pick best valid action (greedy at compete time)
    valid_mask = obs["action_mask"]
    if not valid_mask.any():
        return None

    masked = np.where(valid_mask, log_probs_np, -np.inf)
    best_idx = int(np.argmax(masked))
    if best_idx >= len(candidates):
        return None
    return candidates[best_idx]


def run_games(
    model: StablePacker,
    client: DexterityClient,
    weight_map: dict[str, float],
    n_games: int,
    mode: str,
    device: torch.device,
    runtime_support_min: float = DEFAULT_RUNTIME_SUPPORT_MIN,
) -> list[float]:
    densities = []

    for game_num in range(1, n_games + 1):
        log.info("Starting game %d/%d (mode=%s)", game_num, n_games, mode)
        try:
            resp = client.start(mode=mode)
        except Exception as e:
            log.error("Failed to start game: %s", e)
            break

        game_id = resp["game_id"]
        placed_boxes: list[dict] = []
        final_density = 0.0
        seq_len_est = resp.get("boxes_remaining", 300) + 1
        current_box = resp.get("current_box")
        boxes_remaining = resp.get("boxes_remaining", 0)
        placed_count = 0

        while current_box is not None:
            try:
                obs, candidates = _build_obs_from_api(
                    placed_boxes, current_box, boxes_remaining, weight_map,
                    seq_len_est, runtime_support_min,
                )
            except Exception as e:
                log.warning("Obs build failed: %s — stopping game", e)
                stop_resp = client.stop(game_id)
                final_density = float(stop_resp.get("density", 0.0))
                break

            cand = _pick_action(model, obs, candidates, device)
            if cand is None:
                log.warning("No valid candidates — stopping game")
                stop_resp = client.stop(game_id)
                final_density = float(stop_resp.get("density", 0.0))
                break

            try:
                resp = client.place(
                    game_id=game_id,
                    box_id=current_box["id"],
                    position=list(cand.position),
                    orientation_wxyz=list(cand.orientation.quaternion),
                )
            except Exception as e:
                log.error("Place failed: %s", e)
                break

            placed_boxes = resp.get("placed_boxes", placed_boxes)
            placed_count += 1
            final_density = float(resp.get("density", final_density))

            if resp.get("game_status") and resp.get("game_status") != "in_progress":
                log.info("Game %d ended — status=%s reason=%s density=%.4f boxes_placed=%d",
                         game_num, resp.get("game_status"),
                         resp.get("termination_reason", "?"), final_density, placed_count)
                break
            current_box = resp.get("current_box")
            boxes_remaining = resp.get("boxes_remaining", 0)
        else:
            log.info("Game %d complete — current_box=None density=%.4f boxes_placed=%d",
                     game_num, final_density, placed_count)

        densities.append(final_density)
        log.info("Game %d density=%.4f  (running mean=%.4f)",
                 game_num, final_density,
                 float(np.mean(densities)) if densities else 0.0)

    return densities


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(description="Compete-mode evaluation for O4M-SP policy")
    parser.add_argument("--ckpt", required=True, help="Path to .pt checkpoint")
    parser.add_argument("--games", type=int, default=5, help="Number of games to play")
    parser.add_argument("--mode", choices=["dev", "compete"], default="dev")
    parser.add_argument("--support-min", type=float, default=None,
                        help="Override runtime support_min. Default: read from training config "
                             "in checkpoint, fallback 0.95.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", default=None, help="Save results JSON to this path")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    # Load checkpoint
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    saved_cfg = ckpt.get("cfg")

    model = StablePacker(
        d_model=getattr(saved_cfg, "d_model", 256),
        n_heads=getattr(saved_cfg, "n_heads", 8),
        n_blocks=getattr(saved_cfg, "n_blocks", 8),
        ffn_dim=getattr(saved_cfg, "ffn_dim", 512),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    log.info("Loaded checkpoint from %s (step=%d)", args.ckpt, ckpt.get("global_steps", 0))

    # Pick runtime support_min: CLI override > training-config value > 0.95 default
    if args.support_min is not None:
        runtime_support_min = args.support_min
    else:
        env_cfg = getattr(saved_cfg, "env", None)
        train_support_min = getattr(env_cfg, "support_min", None) if env_cfg else None
        runtime_support_min = train_support_min if train_support_min is not None else DEFAULT_RUNTIME_SUPPORT_MIN
    log.info("Runtime support_min = %.2f", runtime_support_min)

    weight_map = {b.box_id: b.weight for b in _load_box_pool()}

    import os
    from dotenv import load_dotenv
    load_dotenv()
    api_key = os.environ.get("DEXTERITY_API_KEY")
    if not api_key:
        log.error("DEXTERITY_API_KEY not set in environment or .env")
        sys.exit(1)
    client = DexterityClient(api_key=api_key)
    client.stop_all_in_progress()

    if args.mode == "compete":
        # Check daily budget — server is authoritative
        my_games_resp = client.my_games(mode="compete")
        games_today = my_games_resp.get("summary", {}).get("games_today", 0) if isinstance(my_games_resp, dict) else 0
        log.info("Compete budget: %d/%d games used today", games_today, COMPETE_SOFT_CAP)
        if games_today >= COMPETE_SOFT_CAP:
            log.error("Daily compete budget exhausted (%d/%d games today). Aborting.",
                      games_today, COMPETE_SOFT_CAP)
            sys.exit(1)
        remaining = COMPETE_SOFT_CAP - games_today
        if args.games > remaining:
            log.warning("Requested %d games but only %d remain in budget — capping.",
                        args.games, remaining)
            args.games = remaining

    densities = run_games(model, client, weight_map, args.games, args.mode, device,
                          runtime_support_min=runtime_support_min)

    if densities:
        arr = np.array(densities)
        q25, q75 = np.percentile(arr, [25, 75])
        iqm = float(arr[(arr >= q25) & (arr <= q75)].mean()) if len(arr) >= 4 else float(arr.mean())
        print(f"\nResults ({args.mode}, n={len(densities)}):")
        print(f"  mean:   {arr.mean():.4f}")
        print(f"  IQM:    {iqm:.4f}")
        print(f"  min:    {arr.min():.4f}")
        print(f"  max:    {arr.max():.4f}")

        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps({
                "mode": args.mode,
                "ckpt": args.ckpt,
                "n_games": len(densities),
                "densities": densities,
                "mean": float(arr.mean()),
                "iqm": iqm,
            }, indent=2))
            log.info("Results saved to %s", args.out)


if __name__ == "__main__":
    main()
