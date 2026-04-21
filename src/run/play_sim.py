"""Run a packing agent against the local simulator on synthetic box sequences.

This is a sim-only entrypoint — it does not touch the live API, which makes it
useful for:
* local Phase-3/4 sanity checks while the challenge API is pending launch;
* later, parity cross-checks (replay the same sequence against dev-mode API
  once the key is active);
* the Phase-4 tuning loop (`scripts/tune_weights.py`).

Synthetic box sequences are uniform-random over body dims ∈ [lo, hi] m. This
distribution is a **placeholder** — once dev-mode logs exist we can swap in
the real empirical distribution.
"""
from __future__ import annotations

import argparse
import random
import statistics
from typing import Any, Callable

from src.sim.simulator import SimState, run_episode

Agent = Callable[[dict[str, Any], dict[str, Any] | None, SimState], Any]


def synthetic_box_sequence(
    n: int, *, seed: int | None = None, lo: float = 0.15, hi: float = 0.7
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    return [
        {
            "id": f"b{i}",
            "dimensions": [rng.uniform(lo, hi), rng.uniform(lo, hi), rng.uniform(lo, hi)],
            "weight": 1.0,
        }
        for i in range(n)
    ]


AGENT_FACTORIES: dict[str, Callable[[], Agent]] = {}


def _register_factories() -> None:
    from src.heuristic.agent import ExtremePointsDBLFAgent, MultiCriteriaAgent
    from src.heuristic.naive import NaiveFloorAgent

    AGENT_FACTORIES["naive"] = NaiveFloorAgent
    AGENT_FACTORIES["dblf"] = ExtremePointsDBLFAgent
    AGENT_FACTORIES["scorer"] = MultiCriteriaAgent


_register_factories()


def run_games(
    agent_name: str,
    n_games: int,
    seq_len: int,
    *,
    base_seed: int = 0,
    enforce_stability: bool = False,
) -> list[tuple[float, str]]:
    """Returns list of (density, termination_reason) per game."""
    if agent_name not in AGENT_FACTORIES:
        raise ValueError(f"unknown agent {agent_name!r}; choices={list(AGENT_FACTORIES)}")
    results: list[tuple[float, str]] = []
    for i in range(n_games):
        seq = synthetic_box_sequence(seq_len, seed=base_seed + i)
        agent = AGENT_FACTORIES[agent_name]()
        state, reason = run_episode(seq, agent, enforce_stability=enforce_stability)
        results.append((state.density, reason))
    return results


def _summarise(results: list[tuple[float, str]]) -> dict[str, float]:
    densities = [d for d, _ in results]
    reasons = [r for _, r in results]
    out = {
        "n": len(densities),
        "mean": statistics.mean(densities) if densities else 0.0,
        "median": statistics.median(densities) if densities else 0.0,
        "stdev": statistics.stdev(densities) if len(densities) > 1 else 0.0,
        "min": min(densities) if densities else 0.0,
        "max": max(densities) if densities else 0.0,
        "completed": sum(1 for r in reasons if r == "completed"),
        "player_stop": sum(1 for r in reasons if r == "player_stop"),
        "unstable": sum(1 for r in reasons if r == "unstable"),
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", choices=sorted(AGENT_FACTORIES), default="dblf")
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--boxes", type=int, default=40, help="synthetic sequence length")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--enforce-stability", action="store_true")
    args = ap.parse_args()

    results = run_games(
        args.agent,
        args.games,
        args.boxes,
        base_seed=args.seed,
        enforce_stability=args.enforce_stability,
    )
    summary = _summarise(results)
    print(f"agent={args.agent} games={args.games} boxes={args.boxes} "
          f"enforce_stability={args.enforce_stability}")
    print(
        f"  mean={summary['mean']:.4f}  median={summary['median']:.4f}  "
        f"stdev={summary['stdev']:.4f}  min={summary['min']:.4f}  max={summary['max']:.4f}"
    )
    print(
        f"  completed={summary['completed']}  player_stop={summary['player_stop']}  "
        f"unstable={summary['unstable']}"
    )


if __name__ == "__main__":
    main()
