# dexterity-challenge

Solution to the Dexterity Foresight Packing Challenge — pack boxes into a
`2.0 m × 2.6 m × 2.75 m` truck via a REST API, scored by packing density.

Two agents, in order of build:
1. **Heuristic** — Extreme-Points candidate generator + multi-criteria scorer + 1-step lookahead.
2. **Hybrid RL** — same candidate generator, neural value head trained via PPO on a local heightmap simulator.

## Quick start

```bash
# 1. Install deps (uv is required: https://astral.sh/uv)
uv venv
uv sync --extra dev            # heuristic only
uv sync --extra dev --extra rl # + torch/gymnasium/wandb for RL phases

# 2. Copy .env
cp .env.example .env
# then paste your DEXTERITY_API_KEY into .env

# 3. Smoke-check
uv run pytest
```

## Layout

```
configs/   heuristic.yaml, rl.yaml
src/
  api/        REST client + JSONL game logger
  sim/        heightmap simulator, stability, density
  geometry/   6 axis-aligned orientations, Extreme-Points generator
  heuristic/  scorer, lookahead, agent
  rl/         Gymnasium env, PPO policy, trainer, inference
  run/        entrypoints: play_heuristic.py, play_rl.py, evaluate.py
tests/
scripts/     explorer_train.sbatch, replay_game.py, tune_weights.py
docs/        explorer-training.md
logs/        (gitignored) JSONL game logs
checkpoints/ (gitignored) RL weights
results/     committed evaluation summaries
```

## Reproducing results

Not populated yet — see `results/` after Phase 5 and Phase 10.

## API rate discipline

- 50 compete games per day, max 2 concurrent games.
- Dev mode is free and unlimited; use it for tuning and parity checks.
- The API client stops any in-progress games it finds at startup.

## Cluster training

See [docs/explorer-training.md](docs/explorer-training.md) (written in Phase 8) for
step-by-step instructions on running RL training on Northeastern's Explorer cluster.
