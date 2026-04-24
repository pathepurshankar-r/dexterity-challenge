# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

Entry for the Dexterity Foresight Packing Challenge (https://dexterity.ai/challenge). An agent packs boxes, one at a time, into a `2.0 m × 2.6 m × 2.75 m` truck via a REST API. Score is `sum(box_volumes) / (max_x_reached × 2.6 × 2.75)` — so extending the pack front (`max_x`) without adding volume is directly punished.

**Submission deadline: 2026-04-28 17:00 PDT.** Top 5 on public IQM leaderboard advance to 50 frozen private sequences; `#1 with IQM ≥ 0.70` wins $50K. Public leaderboard IQM = middle 50% of your most recent 50 compete games. Currently fielded agent (DBLF heuristic) sits at compete IQM ~0.13; RL target is 0.60+ with a stretch at 0.70.

Two concurrent approaches, one per branch:

* `main` — heuristic: Extreme-Points candidate generator + multi-criteria scorer + 1-step lookahead (`src/heuristic/`). Dev-mode density ~0.82; compete hits a ~0.17 ceiling because DBLF has no stability model and lets `max_x` sprawl under physics settling.
* `feature/GOPT` — RL: same EP candidate generator exposed as a Gymnasium env (`src/rl/gopt_adapter/`), trained with `MaskablePPO` over the vendored [GOPT](https://github.com/Xiong5Heng/GOPT) transformer backbone extended to 6 orientations, warm-started from DBLF behavior-cloning.

PROGRESS.md is the execution log; docs/solution-b-plan.md is the canonical plan; docs/path-to-70-iqm.md explains the scoring wall and why RL is necessary; docs/gopt-evaluation.md is the honest review of the GOPT approach (including projected IQM bands).

## Commands

Uses `uv` locally (not conda). Python 3.11, Python 3.9 venv only for the vendored GOPT smoke.

```bash
# Install / sync
uv sync --extra dev                     # heuristic + tests only
uv sync --extra dev --extra rl          # + torch / sb3-contrib / wandb
uv sync --extra dev --extra rl --extra viz   # + matplotlib / jupyter

# Tests — pytest config is in pyproject.toml ([tool.pytest.ini_options])
uv run pytest                           # full suite, quiet
uv run pytest tests/test_sim_parity.py  # single test file
uv run pytest tests/test_stability_strict.py::test_overhang_x  # single test
uv run pytest -k stability -v           # pattern match

# Play live against the API (reads DEXTERITY_API_KEY from .env)
uv run python -m src.run.play_heuristic --agent dblf --mode dev
uv run python -m src.run.play_heuristic --agent scorer --mode compete
uv run python -m src.run.play_sim --agent dblf --games 20 --boxes 40   # sim-only

# N-game eval with live HTTP viewer at http://localhost:8088/, saves results/<out>.json incrementally
uv run python -m src.run.evaluate --agent dblf --mode compete --games 25 --out phase5_dblf_compete --serve 8088
uv run python -m src.run.evaluate --agent scorer --mode dev --games 10 --no-viz

# RL — local smoke (50k steps, CPU, ~5 min)
uv run python -m src.rl.gopt_adapter.train --config configs/rl.yaml --no-wandb

# RL — evaluate a trained checkpoint live via api_bridge.py (dev by default; strict-filter option uses support_min=0.95)
uv run python scripts/run_rl_compete_eval.py --ckpt checkpoints/ppo/cluster-6268123/ppo_ckpt_4000000_steps.zip --games 5 --mode dev

# Weight tuner for the heuristic scorer (random search over sim games; writes configs/heuristic_tuned.yaml)
uv run python scripts/tune_weights.py --iters 30

# Box distribution scrape (already done — 915-box pool at data/box_distribution.jsonl; re-run only if pool changes)
uv run python scripts/scrape_box_distribution.py --target 1000
```

## Cluster (Northeastern Explorer)

SSH host `pathepurshankar.r@login.explorer.northeastern.edu` (keys preauthorized). Repo lives at `$HOME/dexterity-challenge` on the cluster; **push changes, then `git pull` there before submitting** — the cluster is usually a few commits behind local.

```bash
# One-time: module load + .venv setup are in the sbatch files; they use uv, not conda (environment.yml is legacy)
ssh pathepurshankar.r@login.explorer.northeastern.edu
cd ~/dexterity-challenge && git fetch && git checkout feature/GOPT && git pull

# Check queue before picking GPU type — H200 queue historically 40+ jobs deep, A100 usually shorter
sinfo -p gpu -o '%G %T' --noheader | sort | uniq -c
squeue -u $USER

# Submit jobs (scripts/explorer/)
sbatch scripts/explorer/smoke.sbatch                       # 5k-step sanity on gpu-short, v100
sbatch scripts/explorer/train_part1.sbatch                 # fresh 15M-step training, H200 (override --gres=gpu:a100:1 if H200 busy)
sbatch scripts/explorer/resume.sbatch                      # continues from the newest checkpoint under checkpoints/ppo/*/
sbatch --export=ALL,RESUME_STEPS=10000000 scripts/explorer/resume.sbatch   # custom step delta

# W&B monitoring: compute nodes on Explorer have no outbound internet — wandb.init() hangs even with mode=offline.
# train.py defaults to --no-wandb on cluster; tb events land in checkpoints/ppo/<JOB_ID>/tb/.
# To get curves on wandb.ai, submit wandb_bridge.sbatch on the `short` partition (has internet, replays tb to wandb).

# All jobs are capped at 8h wall. Periodic checkpoints every 2M steps keep you safe from the cut-off —
# a wall-cut job leaves a usable checkpoint; use resume.sbatch to continue.

# Pull artefacts back (from local machine)
rsync -avz pathepurshankar.r@login.explorer.northeastern.edu:dexterity-challenge/checkpoints/ppo/ ./checkpoints/ppo/
```

SLURM settings shared by every production sbatch: `--account=bruce.maxwell`, `--partition=gpu`, `--time=08:00:00`, `--cpus-per-task=16`, `--mem=32G`, `module load cuda/12.1.1`, `source .venv/bin/activate`.

## Architecture

### Data flow (both agents share the sim)

```
                                          ┌──── heuristic path (src/heuristic/, main branch) ────┐
 live API                                  │                                                      │
 (compete/dev)  ──► client.place(...)  ──► SimState replay ──► EP generator ──► scorer/DBLF ──► action
                    src/api/client.py       src/run/play_      src/geometry/    src/heuristic/    │
                                            heuristic.py        extreme_points.py                 │
                                            :_state_from_                                         │
                                            placed_boxes                                          │
                                          │                                                       │
                                          └──── RL path (src/rl/, feature/GOPT) ──────────────────┘
                                                                │
                                                                ▼
 inference:  api_bridge.py   ──► DexterityPackingEnv._build_obs ──► MaskablePPO.predict ──► action
 training:   gopt_adapter/   ──► EmpiricalBoxSampler (data/box_distribution.jsonl, 915 boxes)
             train.py             └► SimState ──► EP candidates ──► obs + action_mask ──► env.step
```

Key invariant: **the local `Heightmap + SimState` has parity with dev-mode API** — density within ±1e-3, positions ±1 mm on 10/10 recorded replays (`tests/test_sim_parity.py`). Everything downstream (RL env, BC collection, api_bridge state reconstruction) trusts this.

### `src/sim/` — the simulator

* `heightmap.py` — 2D grid over the truck floor (100 × 130 cells at 2 cm resolution). Stores top-of-stack z per cell. `_cells()` uses ceil/floor with a tiny epsilon so boxes touching at a face claim disjoint cells (this fixes a phantom-overlap class of bugs).
* `simulator.py::SimState` — `placed_boxes + heightmap + max_x_reached + sum_volume`, density is the API formula over these. `apply_placement()` enforces in-truck bounds + no-overlap + optional `enforce_stability=True` (used for sim-only cascade gating); optional `settle_noise_sigma` perturbs the pose by `N(0, σ)` during RL training. Measured σ = `[3.2, 2.9, 4.5] mm` in `configs/settle_noise_measured.json` from 1038 compete placements.
* `simulator.py::orientation_from_quat` — uses rotation-angle `|q · q_canonical|` (not componentwise tolerance) to map settled quaternions to the 6 canonical axis-aligned orientations. `snap_to_nearest=True` in state replay so a 0.3° jitter doesn't silently drop the box.
* `stability.py` — `is_stable` (COM inside convex hull of supporting cells) and `is_stable_strict` (support_fraction + COM + overhang). Strict is the RL safety filter.

### `src/geometry/` and `src/heuristic/`

EP candidates for each placed box are the three forward AABB corners; `generate_candidates()` returns the Cartesian product of `EPs × 6 orientations` filtered by fit-in-truck, with z snapped to the current top-of-stack ("gravity fall"). `ExtremePointsDBLFAgent` picks `min(z, x, y)`. `MultiCriteriaAgent` scores with 8 weighted features + 1-step lookahead; weights live in `configs/heuristic.yaml` (baseline) / `configs/heuristic_tuned.yaml` (tuned — underperforms DBLF, kept for ablation).

### `src/rl/gopt_adapter/` — the RL stack

* `env.py::DexterityPackingEnv` — Gymnasium env. Obs is a dict `{heightmap (1,100,130), current_box_dims (n_ori,3), ems_list (80,6), action_mask (80,n_ori), current_density, max_x_normalized, boxes_remaining_normalized}`. Action is `Discrete(80 * n_ori)`. Candidate generator sorts by `(z, x, y)` and caps at 80 (GOPT convention). `EnvConfig.mask_enforces_stability` (default off; on in `configs/rl_cluster.yaml`) zeros out cells where `is_stable_strict` fails — this is the fix for sim-to-real cascade learning (2026-04-22).
* `orientations.py` — `GOPT_ORIENTATIONS_2` (identity + Rz90) vs `GOPT_ORIENTATIONS_6` (all). Phase 6c–e used 2; Phase 6f+ use 6. `use_6_orientations=True` everywhere now.
* `model_6ori.py` — subclasses of `vendor/GOPT/model.py::{ActorHead, CriticHead}` that widen the hard-coded `2` to `N_ORIENTATIONS = 6` in three mask reshapes. Vendor is untouched; fork lives in our namespace so `git subtree pull vendor/GOPT` stays clean.
* `box_sampler.py::EmpiricalBoxSampler` — samples from the 915-box pool (`data/box_distribution.jsonl`, committed). `fallback_uniform()` exists but should only fire if the jsonl is missing.
* `reward.py` — two formulations, switched via `configs/rl*.yaml`:
  * `density_delta` (default) — `r_t = Δdensity`; density has max_x in the denominator so a max_x penalty is already implicit.
  * `density_delta_with_maxx_shaping` — adds `+λ · I[Δmax_x < ε]` (A/B arm for "fill behind the front before extending it").
* `bc_train.py` + `scripts/collect_bc_trajectories.py` — DBLF BC warm-start. 10k (obs, action) pairs → 5 epochs CE → `checkpoints/bc_warmstart.pt` (gitignored). BC alone reaches 0.664 sim density at seq_len=300.
* `train.py` — `MaskablePPO` + `ActionMasker(env, _mask_fn)` + `TimeLimit(seq_len + 10)` + `Monitor`. `--warmstart` loads BC weights into the CNN feature extractor (best-effort tensor transfer); `--resume` is a full sb3 restore (policy + optimiser + scheduler + step counter) with `reset_num_timesteps=False` so the wall-cut + restart flow works. `CheckpointCallback` saves every `checkpoint_every // num_envs` per-env steps.
* `api_bridge.py` — inference: reuses `DexterityPackingEnv._build_obs` unchanged so the policy sees the same obs layout. Overwrites `env.state` + `env.box_queue` each step from API responses (`_state_from_placed_boxes`). `strict_filter=True` runs `is_stable_strict` against the policy's top-k logits (support_min=0.95, overhang_max=0.10 at runtime — stricter than the 0.85/0.15 training mask so the policy has exploration breadth but we still reject cascade-prone picks live).

### `src/api/` — REST client

`DexterityClient` wraps `requests.Session`. Reads `DEXTERITY_API_KEY` and `DEXTERITY_API_BASE` from `.env` via `python-dotenv`. Typed exceptions cover every documented 4xx (`InvalidAPIKey`, `GameNotFound`, `InvalidBoxId`, `DuplicatePlacement`, `RateLimited`, `ValidationError`). `stop_all_in_progress()` runs at every agent startup so crashed games don't pile up.

### `vendor/GOPT/`

`git subtree` of https://github.com/Xiong5Heng/GOPT with a vendored Tianshou. **Never `pip install tianshou`** — it would shadow the vendored one which has custom modifications. `python -c "import tianshou; print(tianshou.__file__)"` must resolve under `vendor/GOPT/`.

## Operational constraints — read before editing

1. **`/place` and `/stop` are non-idempotent and must never be retried** (`retry_safe=False` in `DexterityClient._request`). A retry produces 409 `duplicate_placement`; the leaderboard records a forfeit. 5xx on `/place` = accept the failure, game ends at whatever density the server locked in.
2. **The 30 s read timeout is intentional.** Longer (120 s) let physics cascades complete server-side and dropped density ~5 points; 30 s locks in pre-cascade density. Do not raise it for compete.
3. **Compete budget: 50 games/day, soft cap 45.** `src/run/evaluate.py::check_compete_budget` is authoritative (uses server's `games_today`, not a local tally). Never bypass it. Dev mode is unlimited.
4. **Orientation handling is subtle.** In replay use `snap_to_nearest=True`; in `apply_placement` use the strict 5° tolerance. Heavily-rotated settled boxes (post-cascade) still need an axis-aligned AABB in the sim or the policy plans through ghosts — that's why replay snaps.
5. **No `mkdir`/path init beyond what sbatch does.** `checkpoints/`, `logs/`, `wandb/`, `data/bc_dataset.*` are all gitignored and regenerable. `data/box_distribution.jsonl` is committed (915 boxes, scrape is complete).
6. **Explorer compute nodes have no outbound internet.** `wandb.init()` hangs on auth ping even in offline mode. All production sbatch files pass `--no-wandb`; tb events under `checkpoints/ppo/<JOB>/tb/` are the canonical training log. Replay to wandb.ai via `scripts/explorer/wandb_bridge.sbatch` on the `short` partition if live monitoring is wanted.
7. **Resume semantics.** `resume.sbatch` picks the newest `ppo_ckpt_*_steps.zip` across all `checkpoints/ppo/*/` — do not delete old job dirs unless you know the latest checkpoint lives elsewhere. Don't resume across config changes that shift the mask shape or reward formulation: the old policy's "good" actions become mask-invalid and PPO climbs out of a bad basin instead of starting clean (see `train_part1.sbatch` comment for why we went fresh after enabling the stability mask).
8. **PROGRESS.md is the execution log.** Update it **before** each commit with numeric gate results. Commit message format: `phase-<N><letter>(<component>): <summary>`, component ∈ `{rl, sim, api, eval, docs, chore, cluster}`.

## Environment & secrets

`.env` holds `DEXTERITY_API_KEY`, `DEXTERITY_API_BASE`, `WANDB_*`. Gitignored. API key is Rahul Sha's (leaderboard display name "Rahul Sha"). `.env.example` is the template. `WANDB_MODE` should be left `online` locally and forced `offline` or skipped entirely on cluster (sbatch files already handle this).
