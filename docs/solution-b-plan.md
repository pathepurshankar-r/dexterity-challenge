# Solution B Execution Plan (GOPT-based RL) — Canonical

This is the executable version of the Solution B plan, with the Part-1
blocker fixes from `docs/solution-b-plan-review.md` already applied.
Future sessions should follow *this* document, not the original paste,
because the original had several prerequisite references that don't
match the actual repo state.

**Target:** compete-mode IQM ≥ 0.60 median; stretch 0.70 via the
`feature/mcts-inference` branch.
**Branch:** all work on `feature/GOPT` off `main`. Fallback branches
`feature/sb3-fallback` and `feature/mcts-inference` branch off `main`
(never off each other).
**Autonomy:** Claude Code has full permission for `bash`, `git`, `uv`,
package installs, and local file operations. **Cluster (Explorer)
commands are the only human-intervention boundary** — when needed,
emit `CLUSTER_ACTION_REQUIRED.md` with copy-pasteable commands.

---

## Section 0 — Prerequisite checklist (corrected)

Run these before Phase 6a. If any fail, stop and report.

```bash
test -d .git && test -f pyproject.toml && test -d src && echo "OK: in repo" \
    || { echo "FAIL: wrong directory"; exit 1; }
test -f results/phase5_dblf_compete.json && echo "OK: Phase 5 results present" \
    || { echo "FAIL: missing Phase 5 results"; exit 1; }
ls logs/ | grep -c '\.jsonl$' | awk '{ if ($1 >= 20) print "OK: log count "$1; else { print "FAIL"; exit 1 } }'
git status --porcelain | wc -l | awk '{ if ($1 == 0) print "OK: clean"; else print "FAIL: uncommitted" }'
```

Note: `conda` is **not** required locally — we use `uv`. Conda is only
used on the Explorer cluster (Phase 8). Python 3.9 is installed
on-demand by `uv python install 3.9` into the GOPT venv.

---

## Section 1 — Branching protocol

1. Create `feature/GOPT` off `main`:
   ```bash
   git checkout main && git pull origin main
   git checkout -b feature/GOPT
   ```
2. **Do not push to origin until Phase 6a passes its gate.** Holding
   local-only commits avoids leaving a dead branch on origin if the
   GOPT vendor turns out to be unusable and we pivot.
3. Every phase ends with a commit tagged `phase-<X>(<component>): <summary>`
   where `<component>` ∈ {`rl`, `sim`, `api`, `eval`, `docs`, `chore`}.
4. `PROGRESS.md` is updated **before** each commit.
5. Never force-push. Never rewrite history on shared branches.
6. Fallback branches if needed:
   - Phase 6a fails (GOPT vendor won't run) → `feature/sb3-fallback` off `main`.
   - Phase 9 IQM < 0.65 → `feature/mcts-inference` off `main`.

---

## Section 2 — Compete budget guard

- `src/run/evaluate.py` calls `check_compete_budget(client, n_games)` at
  the start of every compete run. Raises `RateLimited` if the server
  reports `games_today ≥ 45` or if `games_today + n_games > 50`.
- Uses `/my-games` summary from the server (authoritative), not our
  local count.
- Dev-mode runs don't touch this guard — dev is unlimited.

---

## Section 3 — PHASE 6: Foundation (local, ~4–5 days)

All seven sub-phases must pass their individual gates before Phase 7.
Phases run in strict order — later phases reference files earlier
phases create.

### Phase 6a — Vendor GOPT and validate (budget: 8h, hard stop 12h)

1. `git subtree add --prefix=vendor/GOPT https://github.com/Xiong5Heng/GOPT.git main --squash`
2. Update root `.gitignore` with:
   ```
   vendor/GOPT/logs/
   vendor/GOPT/wandb/
   vendor/GOPT/checkpoints/
   vendor/GOPT/**/__pycache__/
   vendor/GOPT/.venv*/
   ```
3. Create Python 3.9 env for GOPT (via `uv`, *not* conda):
   ```bash
   uv python install 3.9
   cd vendor/GOPT
   uv venv --python 3.9 .venv-gopt
   source .venv-gopt/bin/activate
   uv pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 \
       --index-url https://download.pytorch.org/whl/cpu
   uv pip install -r requirements.txt
   uv pip install wandb  # for Phase 7+; not tianshou — we use vendored
   uv pip freeze > _installed_versions.txt
   ```
4. **Do NOT `pip install tianshou`** — the vendored `tianshou/` directory
   has custom modifications; pip's version would shadow them. Verify
   after install: `python -c "import tianshou; print(tianshou.__file__)"`
   should resolve to `vendor/GOPT/tianshou/...`.
5. Write a minimal max-steps limiter instead of editing `ts_train.py`:
   ```python
   # vendor/GOPT/_max_steps_wrapper.py
   # Wraps their Trainer so we can stop at a fixed step count.
   ```
6. Run the smoke: override `num_epochs: 1` in a copy of `cfg/config.yaml`
   (= ~40k env steps), `timeout 1800 python ts_train.py --config <copy>`.
7. **Gate:** reward/loss trends the expected direction over the run.
   Parse training log; mean reward of last 25 % vs first 25 % differs
   by ≥ 0.02 in the right direction. Document numbers in PROGRESS.md.
8. If gate fails: try `torch==2.2.0`; if still broken, create
   `feature/sb3-fallback` off main and STOP with a
   `CLUSTER_ACTION_REQUIRED.md`-style explanation (no cluster action
   needed, just a human-review request).

**Commit (if gate passes):** `phase-6a(rl): vendor GOPT + 10k smoke (loss X → Y)`

### Phase 6b — Scrape empirical box distribution (budget: 6h)

- `scripts/scrape_box_distribution.py` plays 200 dev-mode games with
  the Phase 4 DBLF agent (2 concurrent, respects `/my-games`
  `in_progress_games` limit).
- Logs every unique `(box_id, dimensions, weight)` seen in `/start` and
  `/place` responses to `data/box_distribution.jsonl`.
- Gate: ≥ 20,000 unique boxes scraped, distribution stats written,
  KL-divergence vs Phase 5 logs < 0.1.
- `src/rl/gopt_adapter/box_sampler.py` — `EmpiricalBoxSampler` class +
  test.

**Commit:** `phase-6b(rl): scrape empirical box distribution (N=<count>)`

### Phase 6c — Adapter skeleton, 2-orientation sidestep (budget: 8h)

- `src/rl/gopt_adapter/{__init__, env, observations, reward, orientations, stability}.py`.
- Env uses GOPT's native 2-orientation action space (Discrete(160)) to
  reduce bug surface. 6-orientation expansion happens in 6f.
- Load EMS generator from `vendor/GOPT/envs/` (import directly if
  possible; copy with citation header if not).
- Observation dict includes: heightmap, current_box_dims (2 × 3),
  ems_list, action_mask, current_density, max_x_normalized,
  boxes_remaining_normalized.
- `tests/test_env_smoke.py` — 100 random-policy episodes, no crashes,
  mean density ≥ 0.10.

**Commit:** `phase-6c(rl): adapter env skeleton (2-orientation)`

### Phase 6d — Reward functions with A/B harness (budget: 3h)

- `reward.py` with `RewardConfig` dataclass. Two formulations:
  - `"density_delta"` — `r_t = Δdensity` only.
  - `"density_delta_with_maxx_shaping"` — `r_t = Δdensity + λ·I[Δmax_x < ε]`
    (small bonus when placement doesn't advance the pack front).
- Phase 7 A/B will pick the winner on learning speed.
- Tests: 5 hand-built states verify density matches API formula.

**Commit:** `phase-6d(rl): reward formulations + A/B config`

### Phase 6e — Strict stability + stochastic settle from measured noise (budget: 5h)

- `src/sim/stability.py::is_stable_strict` — three conditions: support
  fraction ≥ `support_min`, COM-in-hull, max overhang ≤ `overhang_max`.
  Defaults `0.80 / 0.20`.
- `src/sim/simulator.py::apply_placement` — optional `settle_noise_sigma`
  param; perturbs settled pose by `N(0, σ)` per axis.
- `scripts/measure_settle_noise.py` — scans Phase 5 compete logs, fits
  per-axis σ from sent-vs-settled position deltas. Writes measured σ
  into `configs/rl.yaml` + `configs/rl_cluster.yaml` automatically
  (committed). No hand-tuned defaults left in configs.
- Cascade MC test in training: 3 small perturbations per placement,
  rejected if any triad shifts > 10 cm. Run with probability 0.1 in
  rollouts (cost ~30 ms/call but only 10 % of placements).
- Gate: strict check rejects ≥ 80 % of pre-cascade placements in Phase 5
  logs (concrete test case).

**Commit:** `phase-6e(rl,sim): strict stability + measured stochastic settle`

### Phase 6f — 6-orientation model surgery (budget: 12h, highest-risk phase)

- Fork the relevant classes into `src/rl/gopt_adapter/model_6ori.py`.
- All hardcoded `2`s in `ActorHead`, pairwise-mask construction, and
  item-embedding input become `6`. Action space: `Discrete(80 × 6)`.
- `translate_action(action_idx) → (ems_idx, ori_idx)` helper + round-trip
  unit test.
- Property-based test: valid (ems, ori) set in 6-ori env is a superset
  of the 2-ori set for the same state.
- 100-episode random-policy smoke with 6-ori env; mean density must
  match or exceed the 2-ori baseline.

**Commit:** `phase-6f(rl): GOPT model → 6-orientation action space`

### Phase 6g — BC warm-start from DBLF (budget: 4h)

- `scripts/collect_bc_trajectories.py` — runs DBLF on empirical
  distribution in the local sim, collects 10 k `(obs, action)` pairs.
- Track **skip rate** when DBLF's chosen placement isn't in the top-80
  EMS. Gate: `skip_rate < 0.20` AND `pairs ≥ 8000`.
- `src/rl/gopt_adapter/bc_train.py` — cross-entropy on warm-started
  weights.
- Gate: BC-warmed policy achieves ≥ 0.40 mean density on 100 sim
  episodes.

**Commit:** `phase-6g(rl): BC warm-start (N=<pairs>, skip_rate=<X>, density=<Y>)`

### Phase 6 summary gate (mandatory before Phase 7)

All seven sub-phases must have ✅ status in PROGRESS.md with numeric
gate results. If any yellow/red, stop and request human review.

---

## Section 4 — PHASE 7: Local sanity training (budget: 8h)

- `src/rl/gopt_adapter/train.py` uses GOPT's PPO loop + our 6-ori model
  + empirical env + BC-warmstarted init.
- Hyperparameters from GOPT paper: PPO clip 0.3, GAE λ 0.96, γ 1.0,
  entropy 0.001, lr 7e-5 → 1e-5 cosine.
- 4 parallel envs, 500 k env steps, rollout 2048, batch 64, epochs 8.
- A/B both reward formulations in sequence (`density_delta` vs
  `_with_maxx_shaping`). Seed 42 for both.
- W&B integration: all learning metrics + policy entropy + grad norm.
- **Gate (stricter than original plan):** mean density at end of training
  ≥ BC-warmstart density + 0.05, AND unstable_rate fell ≥ 30 % from
  the first 50 k steps to the last 50 k steps.

**Commit:** `phase-7(rl): 500k local PPO (reward=<picked>, density=<X>, unstable=<Y>)`

---

## Section 5 — PHASE 8: Explorer cluster training

Pure prep work locally; sbatch submission is the human's cluster action.

- `scripts/explorer/train_part1.sbatch` (steps 0 → 20 M) and
  `train_part2.sbatch` (20 M → 40 M, `--dependency=afterok:<part1>`).
  Splitting into two 24 h jobs avoids long-queue penalties.
- `configs/rl_cluster.yaml` — parameters mirror paper + our overrides
  (6 ori, measured settle σ, strict stability).
- `num_envs`: start at 16; if Phase 7 shows GPU memory headroom, scale
  to 32. If the 40 M run doesn't reach the gate, run an additional 20 M
  from the best checkpoint with lr 1e-5 flat (`fine_tune.sbatch`).
- W&B integration:
  - `WANDB_API_KEY` lives in `.env`; sbatch `source ~/.netrc` or
    `export WANDB_API_KEY=...` before training.
  - Project `dexterity-gopt`, run name `cluster-main-<date>`.
  - Log checkpoints as W&B Artifacts (versioning + lineage) alongside
    local filesystem checkpoints.
- `scripts/explorer/eval_checkpoint.py` — 100 sim episodes + **1 – 2
  dev-mode canary games** per checkpoint to catch sim-to-live drift.
- CLUSTER_ACTION_REQUIRED.md documents: one-time conda env setup,
  git pull, sbatch submit, W&B login, expected timing, rsync commands
  for artifact retrieval.
- **Gate:** best checkpoint ≥ 0.55 mean density on 100 sim episodes.
  Abort-signal: **if the 40 M + 20 M runs both miss the gate**, pause
  before Phase 9 and request human review.

**Commit:** `phase-8(rl): cluster training complete, best density <X>`

---

## Section 6 — PHASE 9: Compete evaluation

### Phase 9a — RL-only compete (budget: 2h code + 2 days compete)

- `src/rl/gopt_adapter/agent.py` — checkpoint loader, argmax inference.
- Client timeout tightened to 8 s for RL runs (instead of 30 s), so
  slow server responses fail fast and the `/stop` wrapper can lock in
  pre-cascade density. No pre-emptive wait-cliff detection needed —
  the timeout does it.
- `/stop` wrapper is per-game stateful: tracks rolling peak density;
  calls `/stop` when density drops > 3 points from peak over 5
  placements.
- 25 compete games, incremental results to `results/phase9a_rl_only.json`.
- **Gate:** RL-only IQM ≥ 0.35 (sanity bar; hybrid pushes higher).

**Commit:** `phase-9a(eval): RL-only compete, IQM=<X>, unstable=<Y>`

### Phase 9b — Hybrid α-mix (budget: 3h code + 1 day compete)

- `src/rl/gopt_adapter/hybrid_agent.py` — combines normalized
  heuristic score + normalized RL value-head score.
- α tuned on 50 sim episodes across {0, 0.25, 0.5, 0.75, 1.0}.
- 15 compete games with best α.
- **Gate:** hybrid IQM ≥ max(RL-only, heuristic) + 0.03.

**Commit:** `phase-9b(eval): hybrid α=<X>, IQM=<Y>`

### Phase 9c — Submission agent selection

`results/submission_selection.json` comparing all three agents.
Highest-compete-IQM wins.

**Commit:** `phase-9c(eval): submission agent = <name>, IQM=<X>`

---

## Section 7 — PHASE 10: Final 50-game submission

Unchanged from original plan. Run 50 compete games spread over ≥ 2
days; respect 45/day budget guard. Write `results/final_submission.json`
with IQM + all 50 densities + agent version + config hash.

**Commit:** `phase-10(eval): final submission, IQM=<X>`

---

## Section 8 — Fallbacks

| Condition | Action | Branch |
|---|---|---|
| Phase 6a fails (vendor unusable) | pivot to stable-baselines3 + MaskablePPO | `feature/sb3-fallback` off `main` |
| Phase 9b hybrid IQM < 0.65 | add inference-time MCTS (depth 3, width 4) | `feature/mcts-inference` off `main` |
| Phase 8 both runs miss gate | stop, diagnose, human review | — |

---

## Section 9 — Ground rules

1. Strict phase ordering. No parallel starts.
2. PROGRESS.md updated before each commit.
3. `.env` never committed. API keys via env var only.
4. Checkpoints, logs, wandb dirs, BC datasets: gitignored.
5. vendored `tianshou/` stays vendored; never pip-install it.
6. 45/day compete cap enforced by `evaluate.py` at run start (raises).
7. If a gate fails twice with different fixes attempted, **stop** and
   write a diagnostic note in PROGRESS.md before trying again.
8. Cluster work always goes through `CLUSTER_ACTION_REQUIRED.md`.

---

## Section 10 — Realistic IQM projection

| Stage | Median compete IQM |
|---|---|
| Today (DBLF + defensive fixes) | 0.13 |
| Phase 6g (BC warm-start only) | 0.25 |
| Phase 8 (40 M cluster run) | 0.45 |
| Phase 8 + fine-tune (60 M) | 0.52 |
| Phase 9b (hybrid α-mix) | 0.58 |
| Phase 9 + MCTS stretch | 0.65 |

Plan's own target of 0.60 sits in the upper third of this range.
**0.70 requires the MCTS fallback branch.** This is honest, not
pessimistic.

---

## Section 11 — Begin

1. Verify Section 0 prerequisite checklist.
2. Create `feature/GOPT` off `main`.
3. Initialize `PROGRESS.md` with Phase 6a placeholder.
4. Begin Phase 6a (vendor GOPT).
