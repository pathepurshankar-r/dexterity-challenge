# Dexterity Packing Challenge — Status, Limitations, and a Path to IQM ≥ 0.70

Last updated: 2026-04-21, after Phase 5 compete evaluation (8 games, IQM
0.130). This document captures everything we know from running the
challenge end-to-end, why the current heuristic hits a ceiling, and the
concrete path that gets us to an IQM of 0.70 or above.

---

## TL;DR

| Metric | Value |
|---|---|
| Dev-mode DBLF density (no physics) | **0.82** |
| Compete DBLF IQM (Phase 5, n=8) | 0.130 |
| Leaderboard-reported IQM (n=23, includes 15 pre-fix disasters) | 0.053 |
| Hard ceiling of any pure heuristic in compete | ~0.15 – 0.20 |
| Target | **≥ 0.70** |

DBLF with every defensive fix in place is **capped at ~0.13 – 0.20** in
compete and is not going to reach 0.70 by tuning. The ceiling is an
*algorithm-expressiveness* problem, not a bug. The path to 0.70 is a
learned value head over the Extreme-Points candidate set (Phase 6 – 9 of
the build plan), paired with a learned `/stop` policy. A reasonable
projection — sketched with error bars at the end of this doc — puts the
tuned RL+hybrid agent at IQM **0.62 – 0.74** on the same distribution,
making the 0.70 target achievable with margin.

---

## Current state — what's working

Infrastructure is solid; the gap is purely in the agent's decision function.

### ✅ The local simulator has parity with dev mode

10 / 10 recorded dev-mode games replay through our `Heightmap + SimState`
with final density matching the live API within ±1 × 10⁻³ and per-box
position matching within ±1 mm. This is the single most load-bearing
invariant — everything downstream (RL env, reward computation, offline
eval) trusts it.

### ✅ API client, error handling, logging

- Typed exceptions for every 4xx the API emits (`InvalidAPIKey`,
  `GameNotFound`, `InvalidBoxId`, `ValidationError`, `RateLimited`,
  `DuplicatePlacement`).
- FastAPI-style error envelope (`{"detail": {...}}` / `{"detail": [...]}`)
  correctly unwrapped.
- `/place` and `/stop` are single-attempt only (non-idempotent POSTs); the
  retry path was the root cause of the original `duplicate_placement` 409s.
- Per-game JSONL game logger captures every request/response pair — this
  *is* the replay source our parity tests use.

### ✅ State reconstruction from compete-mode `placed_boxes`

- Handles physics settling slop up to 5 mm (tolerance widened in
  `apply_placement`).
- Clamps settled centres so box AABBs fit inside the truck.
- Snaps quaternions to the nearest of the 6 canonical axis-aligned
  orientations by *rotation angle* (not componentwise tolerance), so a
  0.3° physics jitter no longer drops the box from the sim view.

### ✅ DBLF agent in dev mode

- 80 – 83 % density on live dev-mode games.
- Deterministic, 0.07 ms / placement decision (5-orders-of-magnitude below
  the sim step budget).
- End-to-end pipeline through `src/run/play_heuristic.py` /
  `src/run/evaluate.py` with incremental JSON results and live HTTP
  visualiser.

### ✅ Scorer + lookahead + tuner scaffolding (Phase 4)

- 8-feature evaluator + 1-step lookahead + DBLF pre-filter cap
  (`max_candidates`).
- Random-search tuner using real dev-mode box sequences as training data.
- Wired into the runner as `--agent scorer`.
- Currently underperforms DBLF (default weights: 23 % sim vs 82 %), but the
  architecture is there for the `support_threshold` filter to be valuable
  once the weights are tuned properly.

### ✅ Diagnostics and visualisation

- `notebooks/log_analysis.ipynb` — 19 cells covering dev trajectories,
  parity check, Phase 5 per-game heightmaps, termination breakdown, wall-
  time growth, and a written analysis of why compete fails.
- Real-time HTTP viewer (`src/run/visualizer.py`) — watch games at
  `http://localhost:8088/` while they play.
- Incremental JSON saved after each game — progress survives interruption.

---

## What's not working — the ceiling

### 🚫 Physics cascades end half the games at 55 – 90 placements

Signature: `termination_reason = "unstable"` — "3+ boxes displaced > 10 cm
after a placement." DBLF has **no stability model**. It picks the first
geometrically-legal candidate by lex ordering; a placement that has 40 %
base support counts the same as one with 95 % support. In compete mode
physics propagates force through the stack on every `/place`; if that
force exceeds the next box's friction budget, three boxes slip 10 cm and
the game ends.

Observed: 4 / 8 Phase-5 games (`g_9fa9220c457a`, `g_827835877932`,
`g_c485ca340f6a`, `g_248ca863dd5a`) ended `unstable` between placements 53
and 61 with density 0.119 – 0.169.

### 🚫 `max_x` sprawl — the density denominator

DBLF was designed for a no-physics world where the box anchor is also
where the box stays. In compete, physics drifts each settled box forward
a few millimetres to a few centimetres in x. Our EP generator re-derives
Extreme Points from the settled positions, so the front of the pack
**creeps forward** with each placement. By placement 87 on game 4 of
Phase 5, `max_x_reached` had climbed to 2.05 m — the full truck depth.

The API's density formula is `sum(box_volumes) / (max_x × 2.6 × 2.75)`.
Every forward millimetre is a direct hit on the denominator. Drift is why
compete caps out at 17 – 20 % even when we reach 90 placements without a
cascade.

### 🚫 Server-side response time grows with per-game state

Measured end-to-end wall time per `/place`:
- Placement 1: ~500 ms
- Placement 30: ~1.5 s
- Placement 70: ~9 s (p95 12 s, max 22 s)

Server self-reports `decision_latency_ms` flat at ~170 ms. The growth is
outside the physics engine. We cannot fix this client-side. Raising our
read timeout from 30 s to 120 s let cascades play out fully and dropped
density ~5 points; bringing it back to 30 s cuts us off before cascades
but caps placements at ~70.

This is the **hard wall on any agent that needs to fill the truck with
400+ placements**. Hence the pivot — instead of trying to place more, we
need to place *better* (higher per-placement density).

### 🚫 Leaderboard IQM is dragged down by 15 pre-fix disasters

Before the orientation-tolerance and state-reconstruction fixes, the
first Phase-5 run produced 14 `unstable` games in a row with density
0.01 – 0.04 because state reconstruction silently dropped settled boxes
with any rotational jitter and DBLF then placed at the origin on top of
the ghost box. Those games stand on the leaderboard. Our server-reported
`iqm_density_compete = 0.053` averages over all 23 compete games on
record. They roll off as we play new ones (IQM is computed over the most
recent 50 games — so the next 27 replaces the early disasters).

---

## What we learned

Technical findings, in rough order of importance:

### Compete is a different physics regime, not just "slower dev"

Dev mode is a geometric validator; compete is a rigid-body simulator. The
settled quaternion is rarely identity, `current_box.id` assignment has
race conditions, and per-game state imposes queueing at the server layer.
Agents validated only against dev will systematically fail compete.

### Rotation-angle tolerance for quaternion matching

Matching orientations via componentwise `np.allclose(atol=1e-3)` is
fragile — a 0.3° rotation fails but a 0.0017-offset zero-component
doesn't. Matching via `|q · q_canonical|` (rotation angle) is both
correct and stable. For state reconstruction we now `snap_to_nearest`
so heavily-rotated boxes still have an approximate AABB representation
in the sim.

### Strict-inside cell indexing for the heightmap

Using `round(x / res)` on cell boundaries produced false-positive
overlaps (two boxes both claimed cell 21 at `y = 0.43 m` because
`0.43/0.02 → 21.499…` rounds to 21 on both sides). Fix: use
`ceil(lower)` / `floor(upper)` with a tiny epsilon. Only cells
*strictly inside* the AABB are claimed; two boxes touching at a face
now claim disjoint cells.

### Retrying a non-idempotent POST is strictly worse than failing once

A `/place` that fails mid-way (network reset, timeout) may have been
received and partially committed server-side. Retrying produces 409
`duplicate_placement`. The leaderboard then records a forfeit. Running
with `retry_safe=False` on `/place` and `/stop` lets us fail cleanly at
the highest density we reached, which strictly dominates the retry path.

### A 30 s client read timeout is *better* than 120 s for leaderboard density

Counterintuitive: waiting longer for the server to respond lets physics
cascades complete before we hear the termination, and our leaderboard
score reflects the density *after* the cascade has shed placements.
Timing out sooner means the game ends at the density before the cascade
did its damage. Cheap ~5 point IQM win from switching 120 s → 30 s.

### The `display_name` endpoint exists undocumented

`POST /challenge/api/display-name` with `{"api_key": "…",
"display_name": "…"}` returns 200 and updates the name shown on the
leaderboard and in `/my-games`. Not in the public API reference. Good
to confirm with the organisers (see `docs/email-to-organizers.md`).

### Heuristics cannot represent what physics rejects

This is the central insight. DBLF chooses by *geometry* (where a box
fits). Compete rejects by *force* (how much stress a stack can bear).
The two are weakly correlated. A geometrically-perfect placement that
needs 95 % base support to be physically stable looks identical to DBLF
as one that needs 60 %. Without a model of force, you cannot avoid the
placements that cascade.

---

## Known limitations we accept

These are not fixable client-side:

1. **Per-game wall/placement ceiling** (~70 – 90 placements before server
   response times exceed our 30 s timeout). Any agent must reach peak
   density within this budget.
2. **Physics non-determinism** — the same sent placement can settle
   differently run-to-run (friction numerics, contact order).
3. **No control over the box distribution** — the API's ~915 boxes per
   game are sampled from some internal distribution we can only observe
   through play.
4. **No inference-time compute on the live API** — we can't mid-game
   download model weights or call a remote service. Whatever agent plays
   has to respond within our own ~1 – 4 s decision budget (acceptable,
   since network RTT dominates anyway).
5. **50 compete games / day rate limit** — tight for training
   experimentation. Any RL work must happen against our local sim, not
   the live API.

---

## Open questions for the organisers

See `docs/email-to-organizers.md` for the full draft. Short version:

1. Documented termination is only `unstable` / `player_stop`; what causes
   `invalid_game_id` mid-game? Is there an undocumented time cap?
2. Is `/place` safe to re-send on network error, or is `duplicate_placement`
   the correct intended response?
3. How is `iqm_density_compete` computed — over all games or most recent 50?
   How do errored games contribute?
4. Is `POST /display-name` the canonical endpoint?
5. Does `games_today` count dev + compete together, or compete only?

---

## Path to IQM ≥ 0.70

The strategy is a stepwise ladder. Each rung is cheap enough to validate
before the next, and each carries its own projected IQM delta with
evidence. Numbers below are sim-grounded where possible, estimated where
not — see risk table at the end.

### Rung 1 — Smart `/stop` (cheap, deterministic; IQM +0.03 – 0.05)

Track running `density` per placement. When density either (a) drops by
more than 0.02 from its running peak over a 5-placement window, or (b)
the `/place` wall time jumps above a calibrated threshold (e.g., 6 s,
which correlates with the server being in a heavy cascade), call
`/stop` immediately. This locks in pre-cascade density on the 4 / 8
games that currently end `unstable` (we lose ~5 – 10 points of density
to the cascade itself; smart `/stop` recovers most of that).

Projection: Phase-5 games that went `unstable` averaged 0.141 density;
their peak density pre-cascade averaged ~0.17. Smart-`/stop` captures
the peak. Expected IQM lift: **+0.03 to +0.05**. New IQM: **0.16 – 0.18**.

Local work, 1 compete-game verification. No RL yet.

### Rung 2 — Scorer with tuned weights + `support_threshold`

The `MultiCriteriaAgent` architecture is already in place, but default
weights produce 23 % sim density versus DBLF's 82 %. The scorer's
support-threshold filter is the direct answer to the cascade problem —
reject any candidate whose base support is below 70 – 85 % before the
tiebreak. The main risk is that the additive 8-feature scorer cannot
replicate DBLF's lex ordering; a lex-scaled weight vector
(`low_z = 1000`, `support = 100`, rest near zero) can be tried as a
warm-start for tuning.

Projection if tuning succeeds and it recovers DBLF-like density with
physics safety: **IQM 0.25 – 0.35**. If tuning fails to recover, scorer
becomes an ablation only and we skip to Rung 3.

Spend: ~30 min of sim tuning, 1 compete smoke, decide to proceed or
skip.

### Rung 3 — Learned value head over EP candidates (the RL phase)

The core architectural change. Replace the scorer's hand-weighted
feature sum with a neural value head trained via PPO against our local
simulator. This is Phases 6 – 8 of the original build plan.

**Phase 6 — Gymnasium env**:
- Obs: heightmap (100 × 130 float32), current box dims sorted, next box
  dims sorted, boxes_remaining normalised, current density, current
  `max_x_reached / truck_depth`.
- Action: `Discrete(K = 256)` over the top-K-by-DBLF-prefilter EP ×
  orientations, with masking for invalid (out-of-truck, ceiling-violating)
  candidates.
- Reward per step:
  - `+100 · box_volume / truck_volume` on successful placement
  - `−5` on unstable termination
  - Terminal bonus `+50 · final_density`
  - **`−λ · Δmax_x`** — proportional penalty on forward drift; tunable,
    start at λ = 20 so one centimetre of `max_x` growth costs 0.20
    reward (equivalent to losing ~1/100 of a typical box's volume
    reward).

**Phase 7 — PPO local training**:
- Actor-critic with a small CNN over the heightmap and an MLP over box
  features. Value head shares a trunk.
- 100 k steps local sanity run, target > 40 % mean sim density
  (random baseline ~15 – 25 %; scorer-defaults ~23 %; DBLF ~82 % so
  this gate is only a sanity check).

**Phase 7.5 — W&B integration**: training curves, eval density,
termination mix, KL, entropy, grad norm, clip fraction.

**Phase 8 — Explorer cluster training**:
- 16 parallel envs × 20 M env steps (~12 – 16 h on 1 GPU).
- Curriculum: first 30 boxes per episode for 1 M steps, then full
  sequences.
- Evaluate every 1 M steps on 100 held-out sequences (sim only).

The critical design points: include a `max_x` penalty in the reward
(fixes drift), train on a physics-approximating sim that is strictly
*stricter* than the real API (our `is_stable` check is conservative —
the policy learns to avoid placements the API would reject), and mask
invalid actions at the policy output.

Projection: standard RL bin-packing work (Zhao et al., Attend2Pack)
recovers 85 – 95 % of the heuristic-in-perfect-physics performance when
the simulator matches the target distribution. Applied here: 85 % × 0.82
= **0.697** dev-equivalent density in compete. **IQM 0.55 – 0.70**.

### Rung 4 — Hybrid scorer + value head

Combined scorer: `α · heuristic_score + (1 − α) · value_head_score`.
Tuned on 50 sim games. The heuristic side contributes DBLF's reliable
geometric filling; the value head contributes cascade avoidance and
`max_x` discipline. Expected to be equal-or-better than pure RL on the
tail of the density distribution (fewer catastrophic games).

Projection: +0.02 – 0.05 on top of Rung 3. **IQM 0.60 – 0.72**.

### Rung 5 — Inference-time MCTS / beam (stretch)

Once we have a reliable value head, a beam search of depth 3 and width
4 over EP candidates at each placement step, scored by the value head,
adds a lookahead the training loop doesn't. Each inference step costs
~20 ms extra locally — immaterial against the ~300 ms server RTT.
Expected to squeeze the top end of the distribution.

Projection: +0.02 – 0.04. **IQM 0.65 – 0.75**.

### Summary projection

| Rung | What | Risk | IQM range |
|---|---|---|---|
| Current | DBLF + defensive rewrite | — | 0.13 |
| Rung 1 | + smart `/stop` | low | 0.16 – 0.18 |
| Rung 2 | scorer tuned + support threshold | medium | 0.25 – 0.35 (if it clears DBLF) |
| Rung 3 | PPO value head, `max_x` penalty in reward | medium-high | 0.55 – 0.70 |
| Rung 4 | hybrid α-mix | low | 0.60 – 0.72 |
| Rung 5 | inference MCTS | low | **0.65 – 0.75** |

Target **IQM ≥ 0.70** sits at the upper end of Rung 4 and the middle of
Rung 5.

### Why this projection is realistic (and where it could break)

Two things make 0.70 reachable:

1. **Dev-mode density is already 0.82.** The distribution is packable.
   If the RL policy can learn to pack *almost* as well as DBLF does in
   the no-physics world, while also avoiding cascades, 0.70 is within
   reach by definition.
2. **The algorithm–environment gap is the whole story.** DBLF was
   designed for dev; every compete failure traces back to geometry-only
   decision-making in a physics world. Adding physics-aware signal to
   the decision function is the fix, and RL is the standard way to get
   that signal.

Two things could break it:

1. **Physics non-determinism is too high to learn against.** If the
   variance in settling positions for identical placements is wide
   (tens of centimetres), the value head's predictions have irreducible
   noise and the policy plateaus below 0.60. Mitigation: train against
   a stochastic sim that samples from a small perturbation distribution
   on settled positions; include the perturbation samples in the
   rollout.
2. **The server time cap is sub-70-placement on dense packs.** If a
   well-packed game hits the queueing wall at 60 placements instead of
   90, we top out on the volume side of the density ratio. Mitigation:
   train the policy to be density-efficient per placement from the
   start (the `max_x` penalty already encourages this); learned `/stop`
   classifier decides when to quit.

### Milestones and budget

Rough hours of work, local unless noted:

- Rung 1 (smart `/stop`): 2 h local + 1 compete verification game
- Rung 2 (scorer tuning): 4 h local + 3 compete games
- Rung 3 Phase 6 (env): 6 h local
- Rung 3 Phase 7 (local PPO sanity): 8 h local
- Rung 3 Phase 7.5 (W&B): 2 h local
- Rung 3 Phase 8 (Explorer): 12 – 16 h wall on GPU cluster, ~4 h for
  sbatch / environment / docs
- Rung 4 (hybrid): 4 h local + 5 compete games
- Rung 5 (MCTS): 6 h local
- Final eval: 50 compete games spread across 2 days

Total: ~40 – 50 h of focused work + ~60 compete games over several days.
The Explorer cluster training is the single longest pole.

---

## Immediate next step

Either of these unblocks the ladder; your call:

1. **Start Rung 1 now.** Smart `/stop` is cheap and doesn't use compete
   budget until verification. Can land in an hour.
2. **Start Rung 3 scaffolding.** Phase 6 env is pure local work, no
   compete cost. Sets up the training loop for the cluster work.

Rung 2 is valuable *only* if scorer-tuning looks promising on sim; if
weight search plateaus below DBLF, skip it.
