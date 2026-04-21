# Solution B (GOPT-based) Plan — Final Review

Version reviewed: the full autonomous execution plan shared on 2026-04-21,
after the Phase-5 compete evaluation at IQM 0.130.

This review is written to be **prescriptively actionable** rather than
diplomatic. The plan is a significant improvement over the original
proposal and incorporates most of my earlier feedback. I think it *will*
work, within a specific projection range, but there are about a dozen
concrete issues that need fixing before Phase 6a starts or the
autonomous loop will stall on its first hour. Each item below is tagged
by severity.

## Top-level verdict

**Ship the plan with the fixes in Parts 1 – 3 below.** Do not start Phase
6a until Part 1 ("Prerequisite corrections") is applied, otherwise the
checklist fails against our actual repo state and the loop halts at step
0. The median IQM projection is **0.55 – 0.65** with all fixes applied;
0.70 remains achievable but not expected.

Three things the plan got genuinely right, worth preserving unchanged:

1. **Dual-reward A/B** — `density_delta` vs `density_delta + max_x_bonus`.
   My earlier doc guessed at `λ·Δmax_x` as a penalty; the plan correctly
   points out that density already has `max_x` in the denominator so an
   *additional* penalty double-counts. Having two formulations and
   letting Phase 7 data pick is cleaner than a priori tuning.
2. **Measured settle noise**, not guessed — `scripts/measure_settle_noise.py`
   fits σ from the Phase 5 `placed_boxes` deltas we already logged.
   Critical for sim-to-real transfer; the paper's authors don't do this.
3. **Branching discipline** — feature/GOPT off main, fallbacks off main
   (not off each other), PROGRESS.md + CLUSTER_ACTION_REQUIRED.md
   as the human-intervention boundary, no force-push, no autonomous push
   to origin. This is exactly the collaboration protocol a long-running
   autonomous loop needs.

---

## Part 1 — Prerequisite corrections (**BLOCKERS** — must fix before start)

### 1.1 Section-0 checklist references non-existent files

The plan's first `test -f` lines target files we don't have:

| Check (as written) | Actual state |
|---|---|
| `test -f CLAUDE_CODE_PROMPT.md` | **does not exist** in this repo |
| `test -f results/heuristic_v1.json` | **does not exist**; we have `results/phase5_dblf_compete.json` and 9 other Phase-5/4/3 results files |

**Fix:** rewrite the checklist against reality:
```bash
test -d .git && test -f pyproject.toml && test -d src && echo "OK: in repo" || { echo "FAIL"; exit 1; }
test -f results/phase5_dblf_compete.json && echo "OK: Phase 5 results present" || exit 1
ls logs/ | grep -c "\.jsonl$" | awk '{ if ($1 >= 20) print "OK: log count "$1; else { print "FAIL"; exit 1 } }'
```

### 1.2 `conda` is not installed locally; we use `uv`

The Phase 6a setup assumes `conda create -n gopt python=3.9`. Locally
there is no conda — our project uses `uv` with `pyproject.toml`. The
GOPT vendor's code probably imports its vendored Tianshou via relative
imports regardless of the outer env manager, so we can host it in a uv
venv just as cleanly.

**Fix:** on the local side, use uv:
```bash
uv venv --python 3.9 vendor/GOPT/.venv-gopt
source vendor/GOPT/.venv-gopt/bin/activate
uv pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0
uv pip install -r vendor/GOPT/requirements.txt
```
The cluster side of the plan uses conda — keep it there, Explorer has
`anaconda3/2023.09` as a module, so Phase 8's sbatch flow is fine.

### 1.3 Git remote does exist — the `push -u origin feature/GOPT` works

Verified: `origin` points to `github.com/pathepurshankar-r/dexterity-challenge.git`
and `origin/main` is tracked. The earlier `/install-github-app` failure
was the GitHub App install flow, not `git push`. We can push as normal.

No fix required; note for clarity.

### 1.4 Vendored Tianshou vs. pip-installed Tianshou — resolve before Phase 6a

The cluster setup has this line:
```
pip install wandb tianshou==0.5.0
```
but GOPT ships its own `tianshou/` directory with custom modifications
(Masked PPO, custom collector). If pip installs tianshou 0.5.0 on top,
Python's import order determines which wins — usually the site-packages
version. That silently breaks the custom collector.

**Fix:** **Do not pip-install Tianshou on either local or cluster.** Run
GOPT's code with `PYTHONPATH=vendor/GOPT:$PYTHONPATH` so the vendored
version is picked first. Install `wandb` only:
```bash
uv pip install wandb
```
Verify in Phase 6a that `import tianshou; print(tianshou.__file__)` resolves
to the vendored path.

### 1.5 `ts_train.py --custom-max-steps` flag does not exist upstream

The plan acknowledges this ("If `ts_train.py` doesn't accept it, read
the file and either add a quick max-step guard or kill the process via
timeout"). `timeout`-killing at 1800 s is the simplest route but leaves
a partially-written checkpoint, which is fine for validation.

**Fix (belt-and-suspenders):** write a short `vendor/GOPT/_max_steps_patch.py`
that monkey-patches the trainer to exit at N total steps, and invoke it
instead of editing upstream. Keeps the `vendor/GOPT/` diff clean; easier
to re-subtree-pull later:
```python
# vendor/GOPT/_max_steps_patch.py
import sys
MAX_STEPS = int(sys.argv[sys.argv.index("--max-steps") + 1]) if "--max-steps" in sys.argv else None
# Import the trainer, wrap its step counter with an exit check, then call it
```

### 1.6 `src/rl/gopt_adapter/` doesn't exist yet — plan references empty files

The plan's Phase 6c creates this directory with specific files, but
Phases 6d / 6e / 6f / 6g reference things in it ("populate this later").
If the checklist runs in order, we're referencing empty files. That's
fine as long as each phase creates the file before referencing it.

No fix required — just call out that **phases must run in strict order
(6a → 6b → 6c → 6d → 6e → 6f → 6g)**, not in parallel.

---

## Part 2 — Significant issues (should fix, don't block start)

### 2.1 Phase 7 gate is weak — can be passed without PPO doing anything

Plan gate: "Mean episode density > 0.40 by end of training."
Phase 6g gate: "BC warm-start achieves ≥ 0.40 mean density."

So a 500k-step PPO run that *doesn't learn* still passes Phase 7 — BC
warm-start already cleared the bar.

**Fix:** tighten Phase 7 gate to:
```
Final-density mean ≥ BC-warmstart-density + 0.05
AND unstable_rate falls by ≥ 30% over training
```
Makes the gate actually detect that PPO added value.

### 2.2 `num_envs: 16` on cluster is 8× below paper's setup and may not converge in 40M steps

GOPT paper uses 128 parallel envs for 40M env steps (1000 epochs × 40k
steps per epoch). The plan's `configs/rl_cluster.yaml` uses `num_envs:
16`, probably a memory-budget decision (our heightmap is 10× their grid).

The trouble: fewer parallel envs means **lower data diversity per
rollout**, not just slower wall-clock. The paper's convergence curve in
Fig. 5 assumes 128-env diversity. With 16 envs we may plateau below
their utilization at the same 40M steps.

**Fix:** two options, pick one:

- **Option A (easier).** Accept it and budget 60M steps on the cluster,
  not 40M. Add a Phase 8b explicit "if 40M-step eval < 0.55, continue
  from the best 40M checkpoint for another 20M with the same hyperparams."
- **Option B (better).** Profile GPU memory during Phase 7 local run
  with the real heightmap size; if we can actually fit 32 – 64 envs,
  scale up and keep 40M.

Recommend Option A unless Phase 7 shows memory headroom.

### 2.3 Phase 9a `/stop` wrapper is one step too late

Current spec: "If a `/place` wall-clock exceeds 8 seconds, the *next*
placement decision should call `/stop` instead." By the time we've
observed 8 s wall-clock, we've already paid for that placement (and
likely the physics cascade that made it slow).

**Fix:** use a tighter client read timeout for RL agent runs:
```python
# In src/api/client.py — or pass via DexterityClient(timeout=8.0)
# at call site in src/rl/gopt_adapter/agent.py
client = DexterityClient.from_env(timeout=8.0)
```
When the read timeout fires, our client already raises; we catch it,
call `/stop`, and the game's density is frozen at the last successful
`/place`. Net effect: we cap per-placement latency at 8 s *and* fail
fast when the server is queueing.

### 2.4 No canary dev-mode game after each cluster checkpoint

The plan evaluates each checkpoint on 100 **sim** episodes, which is
the right scale for statistical stability. But sim-to-live drift is
the biggest unknown in this whole project — a checkpoint that looks
great in sim but crashes compete is exactly the failure mode we saw
with DBLF. Running 1 – 2 dev-mode games (free, unlimited) per
checkpoint would catch this early, cheaply, before we commit compete
budget to a bad agent.

**Fix:** extend `scripts/explorer/eval_checkpoint.py` to optionally
take a `--dev-canary N` flag that plays N games against the live dev
API and appends result to the eval JSON. Run with `--dev-canary 2`
every 4M steps (so once every 2 checkpoints — light on dev API).

This is also the earliest warning if the 6-orientation adaptation
introduces a coordinate-system bug we didn't catch in unit tests.

### 2.5 Phase 6a 4-hour budget is optimistic

Activities: git subtree fetch, uv venv + Python 3.9 install (3.9 is
past end-of-life in a lot of distros — may need pyenv), pip install
torch 2.1 + GOPT's requirements.txt (will include dependencies
potentially conflicting with our existing ones if envs aren't isolated),
patch the max-steps limiter, run 10k steps (unknown wall time on CPU —
could be 30 – 60 min for a 128-env GOPT default), parse log and read
metrics.

Realistic: **6 – 8 hours.** If the vendored Tianshou needs a torch
2.1 → 2.2 bump (plan hedges this), another 2 – 3 hours of debugging.

**Fix:** rewrite Phase 6a time budget to 8 hours with a **hard stop
at 12 hours**. If the vendor smoke run doesn't pass in 12 hours of
trying, pivot to `feature/sb3-fallback` rather than continuing to
burn time.

### 2.6 BC data collection edge case in Phase 6g is underspecified

Plan: "DBLF may sometimes choose a placement that isn't in the top-80
EMS candidates our env exposes. In those cases, skip the pair (don't
train on invalid actions)."

Silent skipping is dangerous — if DBLF's placements systematically
don't land in our top-80 EMS (because EMS and EP generators produce
different candidate sets), we'd filter out most of the data without
noticing. Our 10k-pair target could shrink to 500.

**Fix:** track the **skip rate** as a metric, log it prominently in
PROGRESS.md, and gate Phase 6g on:
```
skip_rate < 0.20 AND total_retained_pairs >= 8000
```
If skip rate is high, it's evidence that EMS ≠ EP in ways that matter,
and we need to either (a) enrich our top-80 EMS selection to include
DBLF's choices, or (b) train BC on the argmax-over-EMS that's closest
to DBLF's choice instead of exact-match.

### 2.7 Reward shaping: `terminal_bonus_coef: 5.0` may drown the step rewards

The step rewards are `Δdensity`, which over 120 placements typically sum
to 0.4 – 0.8 total. Terminal bonus of `5.0 * final_density` = 2.5 – 4.0
per episode, i.e. **4 – 10× the total step reward**. PPO will optimize
heavily toward the terminal signal; the step rewards become noise. That
can actually work (sparse-reward RL is a thing) but it's a big design
choice worth making deliberately.

**Fix:** either lower `terminal_bonus_coef` to 1.0 (so step and terminal
are balanced) **or** make it an explicit A/B arm in Phase 7's sweep
alongside the reward-formulation A/B.

### 2.8 The plan's 0.60 IQM target implicitly assumes cluster training converges

If Phase 8 misses its gate and the fine-tune also misses, the plan
pivots to `feature/mcts-inference` as a stretch — but MCTS doesn't
magically fix a badly-converged policy, it just amplifies a decent one.
If the base policy is weak, MCTS hallucinates confidence.

**Fix:** add an explicit **"if Phase 8 final checkpoint IQM < 0.30 on
25 compete games, pause and request human review before Phase 9b."**
Prevents the loop from spending 40+ compete games on an agent that's
going to end up below DBLF.

---

## Part 3 — Minor issues (worth fixing while here)

### 3.1 W&B API key and entity handling

Plan says `wandb login` interactively during cluster setup. Sbatch
jobs aren't interactive; the API key must be in an env var or in
`~/.netrc` before submission. Add to Phase 8 prep:

```bash
# Before sbatch submission, on Explorer:
export WANDB_API_KEY=<paste from wandb.ai/authorize>
wandb login --relogin  # writes ~/.netrc non-interactively

# Or put WANDB_API_KEY in .env (already gitignored) and source it in sbatch.
```

Also: **set `WANDB_PROJECT=dexterity-gopt`** in the env (not as a CLI
arg) so accidental re-runs don't end up in the default project.

### 3.2 Checkpoint artifact management

Plan transfers checkpoints via rsync. Fine, but W&B's **Artifacts**
system gives us versioned checkpoints with lineage (which code commit,
which hyperparams) for free — and the cluster already has the wandb
dependency installed for logging. Cheap upgrade:

```python
# In scripts/explorer/train.sbatch's main loop, after each checkpoint:
run.log_artifact(ckpt_path, type="checkpoint", name=f"step-{step}")
```
Then locally: `wandb.Api().run(...).file("cluster_best.pt").download()`
beats ssh rsync and works after the cluster host reboots.

### 3.3 Compete usage tracker

The plan specifies `results/compete_usage.jsonl` but doesn't say
**when** we write to it. It needs to be written by the API client
*inside* `place()` / `start()` after a successful call, otherwise we
can drift from the server's count.

**Fix:** add a `CompeteUsageTracker` helper in `src/api/client.py`
that appends one line to `compete_usage.jsonl` on every compete
`/start` response, and have `DexterityClient.start(mode="compete")`
call it. Also: use `summary.games_today` from `/my-games` on startup
to initialize the daily window instead of our own count — the server
is authoritative.

### 3.4 Stochastic settle σ = `[0.003, 0.003, 0.002]` is a guess

The plan's config has a guessed σ (3 mm x, 3 mm y, 2 mm z). Phase 6e
is supposed to measure it from Phase-5 `placed_boxes` deltas. Phase 6e
should **write the measured σ into `configs/rl_cluster.yaml`** and
commit the updated config, so there's no stale hardcoded number.

### 3.5 `/stop` wrapper density-drop detection lives in the wrapper, not the agent

Correct design. But the wrapper needs to see per-placement density
history, which means it has to be instantiated per-game (not
per-agent). Clarify in the implementation that the wrapper is
stateful on a per-game basis and its state resets on new-game boundary.

Not a bug, just a correctness-easy-to-miss detail.

### 3.6 Phase 6a "feature/sb3-fallback off main" — will fallback carry Phase 5 fixes?

When we branch feature/sb3-fallback off `main`, we get every Phase 0 – 5
commit automatically (they're on main). ✓ Fine.

But if we make Phase 6 improvements on `feature/GOPT` that belong in
the fallback too (e.g., the tightened stability in Phase 6e, stochastic
settle in Phase 6e, strict cell convention — these are already on main
actually from our current work), we need to be careful not to
duplicate. Worth merging the Phase-6b / 6d / 6e improvements to `main`
once they're validated, so both branches share them.

**Fix:** after Phase 6e validates on feature/GOPT, open a cherry-pick
PR to main for the sim / env / reward / stability improvements
(Phase 6d and 6e — language-neutral code, not GOPT-specific). Then
fallback branch inherits them automatically.

### 3.7 Phase 8's 48h wall time on Explorer

Explorer's SLURM queue can have long wait times, and a 48h job is more
likely to hit wait-queue penalties than a 24h one. Two 24h chunks with
explicit resume-from-checkpoint would be friendlier queuing-wise.

**Fix:** split into two sbatch jobs: `train_part1.sbatch` (0 → 20M
steps) and `train_part2.sbatch` (20M → 40M, resumes from part1's last
checkpoint). Phase 8 CLUSTER_ACTION_REQUIRED.md submits both with a
dependency: `sbatch --dependency=afterok:<part1_jobid> train_part2.sbatch`.

---

## Part 4 — IQM projection, revised

Re-estimating with this plan's specific choices + my proposed fixes:

| Stage | Agent | Sim density | Compete IQM |
|---|---|---|---|
| Today's baseline | DBLF + defensive fixes | dev 0.82 | 0.13 |
| Phase 6g | BC warm-start only | 0.50 – 0.55 | 0.20 – 0.30 |
| Phase 7 | Local 500k PPO from BC | 0.55 – 0.62 | not measured |
| Phase 8 | 40M-step cluster w/ stochastic settle + strict stability | 0.60 – 0.68 | **0.38 – 0.52** |
| Phase 8 fine-tune +20M | with lr 1e-5 flat | 0.62 – 0.70 | **0.45 – 0.58** |
| Phase 9a | RL-only compete + smart `/stop` | 0.62 – 0.70 sim | **0.45 – 0.58** |
| Phase 9b | Hybrid α-mix | 0.65 – 0.72 sim | **0.52 – 0.65** |
| Stretch | + MCTS inference (feature/mcts-inference) | - | **0.58 – 0.72** |

**Median bet for the submission agent IQM: 0.55.** The 0.60 plan
target is the upper third. 0.70 is accessible only through the
stretch MCTS branch, and even then not certain.

Where I'm more conservative than the plan's own projection (plan says
0.58 – 0.65 for hybrid):

- The 30 s server-side response-time ceiling at ~90 placements is a
  hard cap on *any* agent. Getting a dense pack in < 90 placements
  from a 915-box pool means the agent has to be genuinely good at
  picking big-volume boxes efficiently, which is a non-trivial
  distribution-awareness skill.
- The `unstable` rate has to fall below 10% for the IQM math to work
  (currently 50%); physics non-determinism sets a floor on how low
  unstable can go no matter how conservative the policy is.
- Our local sim can be strict in both directions: we can reject more
  than physics does, but we can't guarantee that *every* rejection
  is a real cascade-preventer. Too-strict stability filters lose
  density points we could have kept.

Where I agree with the plan's projection:

- 0.82 dev-density is a strong upper bound that shows the distribution
  is packable.
- Cross-attention transformer is the right expressiveness for
  candidate-choosing; it will beat DBLF's lex tiebreak on the space
  of features that matter (shape compatibility, corner bonuses,
  next-box fit).

---

## Part 5 — Recommended first 24 hours of execution

If you green-light the plan with the fixes above, here's what I'd do
in the first work-day of autonomous execution (roughly 10 hours of
useful activity, spread across calendar time):

1. **Hour 0 – 0.5.** Apply Part-1 fixes to the plan document itself
   (update the Section 0 checklist, replace conda with uv, patch the
   vendor max-steps approach). Commit on main as
   `docs: plan corrections pre-phase-6a`.
2. **Hour 0.5 – 1.** Create `feature/GOPT` off main, initialize
   `PROGRESS.md` with empty Phase 6a entry.
3. **Hour 1 – 3.** Phase 6a setup: `git subtree add vendor/GOPT`,
   `uv venv --python 3.9`, install torch 2.1 + GOPT requirements,
   write the max-steps monkey-patch.
4. **Hour 3 – 5.** Phase 6a smoke: run 10k-step GOPT with their
   default config using `timeout 1800` plus the patch. If the loss
   trend-down gate passes, commit `phase-6a(rl): ...`.
5. **Hour 5 – 11.** Phase 6b: write `scripts/scrape_box_distribution.py`,
   run it for 200 dev games (2 concurrent on our single key, so ~2 – 3
   hours of API time in the background while writing 6c code).
   While waiting, start 6c code scaffolding; 6b doesn't block 6c
   structurally, just its tests.

That's roughly Phase 6a + 6b + 6c-skeleton done in one day. Phase
6d – 6g over the next 2 days. Phase 7 (500k local PPO) the day
after. Phase 8 sbatch submitted end of week.

**Hard constraint:** by end of Phase 6g, PROGRESS.md must show all
seven sub-phase gates passed. If any yellow/red → request human
review before continuing.

---

## Part 6 — What I would NOT do (even though the plan allows it)

1. **Auto-push `feature/GOPT` to origin.** The plan says to
   `git push -u origin feature/GOPT` immediately for human visibility.
   I'd hold local-only commits until Phase 6a gate passes. If the
   vendor is broken and we pivot, we avoid leaving a dead branch on
   origin that future contributors have to guess at.
2. **Skip Phase 6a vendor validation** in favour of diving straight
   into the adapter. The vendor-compat risk is the single highest-
   probability failure mode of this whole project; it deserves its
   dedicated gate.
3. **Train the reward A/B in parallel on the cluster.** The plan says
   do A/B locally in Phase 7; agreed. Running both on the cluster at
   40M steps each is 2× the compute for one data point.

---

## Part 7 — Final recommendation

**Proceed with the plan, applying the Part-1 fixes as a prerequisite
and the Part-2 / 3 fixes as in-flight corrections.** The plan's
structure (branching, gates, W&B, autonomous loop with human only at
the cluster boundary) is sound and maps well to what we've learned
about the competition's behaviour. The IQM median projection is
**0.55**, range 0.45 – 0.65 depending on how the physics sim-to-real
gap resolves. 0.70 is a stretch that probably requires the MCTS
fallback branch.

Two decision points for you, before I start:

1. **Should I apply the Part-1 fixes to the plan document and commit
   them on main, or do you want to edit the plan yourself first?**
   I'd rather you edit — your plan, your document — but I can do it
   if you prefer.
2. **Compete budget discipline: 45/day guard.** The plan specifies it;
   do you want `src/api/client.py` to enforce it (raise an exception
   if a compete call would exceed), or only warn? I'd make it raise
   by default so the autonomous loop can't accidentally burn the
   budget on a bug.

Give me the go signal with those two decisions and I'll start Phase 6a.
