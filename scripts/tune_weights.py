"""Random-search tuner for the MultiCriteriaAgent weights.

Uses box sequences extracted from dev-mode JSONL logs as the "training"
distribution — much closer to the real API distribution than the
uniform-random synthetic sequences. For each candidate weight set, plays
``--games`` full episodes on the local simulator and records mean density.

Outputs:
* prints a leaderboard at the end
* writes ``results/phase4_tune_best.json`` (best weights + metrics)
* writes ``configs/heuristic_tuned.yaml`` (ready-to-use config)

Run:
    uv run python scripts/tune_weights.py --iters 30 --games 5
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

from src.heuristic.agent import DEFAULT_WEIGHTS, MultiCriteriaAgent
from src.sim.simulator import run_episode

LOG_DIR = Path("logs")
RESULTS = Path("results/phase4_tune_best.json")
TUNED_CONFIG = Path("configs/heuristic_tuned.yaml")


def _extract_box_sequence(log_path: Path) -> list[dict[str, Any]]:
    """Pull every unique box (by id) the API offered in a dev-mode game."""
    boxes: dict[str, dict] = {}
    for line in log_path.read_text().splitlines():
        if not line.strip():
            continue
        ev = json.loads(line)
        kind = ev.get("kind")
        payload = ev.get("payload", {})
        if kind == "start":
            cb = payload.get("current_box") or {}
            if cb.get("id") and cb["id"] not in boxes:
                boxes[cb["id"]] = cb
        elif kind == "place_response":
            cb = payload.get("current_box") or {}
            if cb and cb.get("id") and cb["id"] not in boxes:
                boxes[cb["id"]] = cb
    return list(boxes.values())


def _load_sequences(n: int, max_boxes_per_seq: int) -> list[list[dict]]:
    logs = sorted(LOG_DIR.glob("*_dev_*.jsonl"))
    seqs: list[list[dict]] = []
    for p in logs:
        seq = _extract_box_sequence(p)
        if seq:
            seqs.append(seq[:max_boxes_per_seq])
        if len(seqs) >= n:
            break
    return seqs


def _sample_weights(rng: random.Random) -> dict[str, float]:
    return {
        "surface_contact": rng.uniform(0.0, 3.0),
        "wasted_volume": rng.uniform(0.0, 3.0),
        "support": rng.uniform(0.0, 3.0),
        "height_variance": rng.uniform(0.0, 2.0),
        "corner_bonus": rng.uniform(0.0, 2.0),
        "low_z_bonus": rng.uniform(0.0, 2.0),
        "front_anchor": rng.uniform(0.0, 3.0),
        "next_box_fit": rng.uniform(0.0, 2.0),
    }


def _evaluate(weights: dict[str, float], seqs: list[list[dict]],
              support_threshold: float, top_k: int, lambda_: float) -> float:
    densities: list[float] = []
    for seq in seqs:
        agent = MultiCriteriaAgent(
            weights=weights, support_threshold=support_threshold,
            top_k=top_k, lambda_=lambda_,
        )
        state, _ = run_episode(seq, agent)
        densities.append(state.density)
    return statistics.mean(densities) if densities else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--games", type=int, default=5)
    ap.add_argument("--boxes", type=int, default=200,
                    help="max boxes per sequence (truncate logs to this length for speed)")
    ap.add_argument("--top-k", type=int, default=1, help="scorer top-k for lookahead")
    ap.add_argument("--lambda-", dest="lambda_", type=float, default=0.0)
    ap.add_argument("--support-threshold", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    seqs = _load_sequences(args.games, args.boxes)
    if not seqs:
        print("No dev-mode logs in logs/. Run play_heuristic --mode dev a few times first.")
        return
    print(f"tuning on {len(seqs)} sequences, truncated to ≤{args.boxes} boxes each, "
          f"iters={args.iters}")

    rng = random.Random(args.seed)

    # 0) Baseline — default weights
    baseline_score = _evaluate(
        DEFAULT_WEIGHTS, seqs, args.support_threshold, args.top_k, args.lambda_
    )
    print(f"  baseline (default weights): mean density = {baseline_score:.4f}")

    best_score = baseline_score
    best_weights = dict(DEFAULT_WEIGHTS)
    history: list[tuple[float, dict[str, float]]] = [(baseline_score, dict(DEFAULT_WEIGHTS))]

    for i in range(args.iters):
        w = _sample_weights(rng)
        s = _evaluate(w, seqs, args.support_threshold, args.top_k, args.lambda_)
        history.append((s, w))
        marker = "  "
        if s > best_score:
            best_score = s
            best_weights = w
            marker = "★ "
        print(f"{marker}iter {i+1:03d}/{args.iters}: mean={s:.4f}  "
              f"surf={w['surface_contact']:.2f} sup={w['support']:.2f} "
              f"front={w['front_anchor']:.2f} low_z={w['low_z_bonus']:.2f}")

    print(f"\nbest: {best_score:.4f} (baseline {baseline_score:.4f})")
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps({
        "n_sequences": len(seqs),
        "n_iters": args.iters,
        "baseline_density": baseline_score,
        "best_density": best_score,
        "best_weights": best_weights,
        "settings": {
            "support_threshold": args.support_threshold,
            "top_k": args.top_k,
            "lambda_": args.lambda_,
        },
        "top5": [
            {"density": s, "weights": w}
            for s, w in sorted(history, key=lambda t: -t[0])[:5]
        ],
    }, indent=2))

    # Write a ready-to-use tuned config
    TUNED_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    TUNED_CONFIG.write_text(yaml.safe_dump({
        "candidates": {"max_candidates": 256},
        "scorer": {
            "weights": best_weights,
            "support_threshold": args.support_threshold,
        },
        "lookahead": {"top_k": args.top_k, "lambda_": args.lambda_},
        "stop": {"peak_drop_threshold": 1.0, "window": 5, "min_placements": 50},
        "_meta": {
            "baseline_density": baseline_score,
            "tuned_density": best_score,
            "n_sequences": len(seqs),
            "n_iters": args.iters,
        },
    }, sort_keys=False))
    print(f"\nwrote {RESULTS} and {TUNED_CONFIG}")


if __name__ == "__main__":
    main()
