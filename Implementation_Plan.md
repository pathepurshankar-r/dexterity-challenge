# Implementation Plan: Dexterity Foresight API Challenge Agent

## Goal

Build a robust online 3D packing agent that reaches 35% IQM density first, then scales toward 70% IQM density. The system should use a simulator-backed planner, not raw continuous-action RL.

Core strategy:

1. Build an API-compatible local environment.
2. Build a deterministic geometry-first planner that can hit the 35% target.
3. Add physics validation and calibration to avoid collapse.
4. Add lookahead search to push density upward.
5. Add learned candidate ranking, value prediction, and collapse-risk prediction.
6. Select final policies by IQM and collapse risk.

## Non-negotiable design decisions

- Candidate generation is discrete and constrained.
- The planner considers the 6 axis-aligned orientations first.
- Reward is based on target-density margin:

```text
r_margin = volume(box) - rho * 7.15 * max(0, new_max_x - old_max_x)
```

- `rho = 0.35` for the immediate target.
- `rho = 0.70` for the final target.
- Physics safety overrides density.
- Stop is a normal action.
- API-settled state is the source of truth.
- Models rank and prune candidates; they do not directly control raw poses.

## Phase 0: Repository, environment, and API contract

### Objective

Create a reliable codebase foundation and a typed wrapper around the challenge API.

### Build

- Repository layout.
- Config system.
- API client.
- Typed data models for truck, box, placed box, game state, and action.
- Structured logging.
- Replay format.
- Basic CLI entry points:
  - `run_dev_game.py`
  - `run_compete_game.py`
  - `stop_game.py`
  - `replay_game.py`

### Key implementation details

- Store raw API request/response JSON before parsing.
- Validate that submitted `box_id` equals `current_box.id`.
- Normalize all dimensions and positions to meters.
- Treat API post-settlement `placed_boxes` as authoritative.
- Never start compete games accidentally.
- Enforce the 2-in-progress-game limit defensively.

### Tests

- API response parsing.
- Error handling.
- Game-state serialization.
- Replay read/write.
- Density calculation.

### Acceptance criteria

- One command starts and completes a naive dev-mode game.
- Every API interaction is logged.
- Stale box IDs, invalid positions, and malformed quaternions are caught before submission.

### Exit artifact

- Working API harness and replay system.

## Phase 1: Canonical state builder

### Objective

Convert API responses into exact planner-ready state.

### Build

- AABB computation for each settled box.
- Exact placed volume.
- `max_x_reached`.
- Density calculator.
- Support graph skeleton.
- Occupancy grid.
- Height map over X-Y.
- X-frontier map over Y-Z.

### Key implementation details

For axis-aligned candidates, maintain exact box extents:

```text
x_min = center_x - dim_x / 2
x_max = center_x + dim_x / 2
```

Repeat for Y and Z.

Support graph:

- Floor supports boxes with `z_min` near 0.
- Box A supports Box B if B's bottom face is close to A's top face and X-Y overlap area is positive.
- Store support area and center-of-mass margin.

Maps:

- Height map resolution: start with 2 cm or 3 cm.
- X-frontier map resolution: start with 2 cm to 5 cm.
- Coarse 3D grid for void estimation: start with 3 cm to 5 cm.

### Tests

- Density equals challenge formula on synthetic states.
- AABB extents are correct for all 6 axis-aligned orientations.
- Support graph detects floor support and stacked support.
- Maps update correctly after placement.

### Acceptance criteria

- State builder can ingest any API response and produce deterministic internal state.
- Computed density matches API density within tolerance.

### Exit artifact

- `CanonicalState` object used by all downstream modules.

## Phase 2: Deterministic 35% geometric planner

### Objective

Build a fast geometry-only planner that should reach or approach 35% IQM without learned models.

### Build

- Six-orientation enumerator.
- Extreme-point candidate generator.
- Gravity-drop candidate generator.
- Bounds filter.
- Collision filter.
- Support filter.
- Target-margin scorer.
- Simple stop policy.

### Candidate generation

For each box orientation:

1. Generate candidate lower-front-left corners from:
   - truck origin,
   - box right faces,
   - box back faces,
   - box top faces,
   - wall-adjacent points,
   - known low-void pockets.
2. Convert lower-front-left corner to center position.
3. Gravity-drop the box onto floor or support boxes.
4. Deduplicate by rounded center and orientation.

### Filters

Reject if:

- any extent is outside truck bounds,
- candidate intersects an existing AABB,
- support fraction is below threshold,
- center of mass is outside support polygon,
- placement creates excessive trapped low void,
- candidate extends `max_x_reached` with poor margin gain.

Initial thresholds:

```text
support_fraction_min_floor = 1.00
support_fraction_min_stack = 0.90
com_margin_min = 0.01 m
candidate_limit_after_filter = 512
```

### Score

Use target-density margin:

```text
score =
    1.0 * (box_volume - 0.35 * 7.15 * delta_max_x)
  - 2.0 * unsupported_fraction
  - 1.0 * trapped_low_void
  - 0.5 * frontier_roughness
  + 0.2 * bracing_contact
```

### Stop rule

Stop if no candidate satisfies safety filters or if all candidates have negative risk-adjusted value:

```text
stop if max_candidate_score < -epsilon
```

Use conservative `epsilon = 0.0` at first, then tune.

### Tests

- Candidate generator finds flush floor placements.
- Collision filter rejects overlapping boxes.
- Support filter rejects floating boxes.
- Planner places boxes without exceeding truck dimensions.
- Stop action triggers when no feasible candidate exists.

### Acceptance criteria

- Beats naive DBLF or row-packing baseline in local/dev tests.
- Produces interpretable placements.
- Produces zero invalid API actions in dev mode.

### Exit artifact

- `planner_35_geometric` baseline.

## Phase 3: Fast local simulator without physics

### Objective

Build an offline environment for large-scale planner testing and training-data generation.

### Build

- `LocalPackingEnv` with API-like reset, step, status, and stop semantics.
- Synthetic and logged box-sequence loaders.
- Dev-mode semantics: boxes land exactly where commanded.
- Reward computation.
- Episode statistics.
- Batch evaluation runner.

### Environment API

```python
obs = env.reset(sequence=sequence)
obs, reward, done, info = env.step(action)
obs = env.status()
summary = env.stop()
```

The observation should mirror the challenge API enough that the same planner can run against local, dev, and compete modes.

### Metrics

- Density.
- IQM density.
- Median density.
- Mean density.
- Bottom-quartile density.
- Stop rate.
- Invalid-action rate.
- Average `max_x_reached`.
- Trapped low void.
- Frontier roughness.

### Acceptance criteria

- Can run at least 10,000 local episodes overnight.
- Planner code is identical across local and API modes except for environment adapter.
- Produces replay files compatible with visual/debug tooling.

### Exit artifact

- High-throughput geometry simulator and evaluation harness.

## Phase 4: Reward and metric instrumentation

### Objective

Make optimization target explicit and measurable.

### Build

- Target-density margin reward for arbitrary `rho`.
- Collapse-risk penalty interface.
- Void metrics.
- Frontier metrics.
- Support metrics.
- Bracing/contact metrics.
- Policy selection dashboard or reports.

### Reward functions

Immediate reward:

```text
r =
    normalize(r_margin)
  - lambda_void * trapped_low_void
  - lambda_rough * frontier_roughness
  - lambda_support * unsupported_fraction
  - lambda_shift * predicted_shift
  - lambda_risk * collapse_probability
```

Terminal score for model selection:

```text
objective = IQM(density) - alpha * collapse_rate - beta * bottom_quartile_regression
```

Suggested initial values:

```text
rho = 0.35
lambda_void = 1.0
lambda_rough = 0.5
lambda_support = 2.0
lambda_shift = 2.0
lambda_risk = 20.0
alpha = 5.0
beta = 1.0
```

### Acceptance criteria

- Every placement has a decomposed score breakdown.
- Every evaluation has IQM and bottom-quartile metrics.
- Planner weight changes can be compared via fixed-sequence ablations.

### Exit artifact

- Reward and evaluation module used by planner, training, and reports.

## Phase 5: Physics simulator prototype

### Objective

Create a local physics validation backend to reduce compete-mode instability.

### Build

- Physics scene builder from `CanonicalState`.
- Rigid cuboid bodies.
- Truck floor and side constraints.
- Gravity and contact simulation.
- Candidate placement simulation.
- Settled-state extraction.
- Displacement measurement.
- Unstable-event prediction.

### Backend recommendation

Start with PyBullet or MuJoCo for quick correctness. Move to Isaac/PhysX or a faster custom pipeline if throughput becomes limiting.

### Simulation flow

For each candidate:

1. Load current settled state.
2. Add candidate box at requested pose.
3. Simulate until sleep or max simulation time.
4. Extract settled poses.
5. Compute displacement of all previous boxes.
6. Mark candidate unstable if 3 or more previous boxes move more than 10 cm.
7. Return predicted settled state and risk features.

### Conservative physics parameter ensemble

Evaluate top candidates under randomized parameters:

```text
friction in [0.3, 0.8]
mass_scale in [0.85, 1.15]
position_noise in [-0.005, 0.005] m
contact_offset varied across a small grid
solver_iterations varied across a small grid
```

Accept candidates only if they remain stable across the ensemble.

### Tests

- Floor drop settles correctly.
- Unsupported box falls.
- Stable stack remains stable.
- Unstable stack causes displacement.
- Collision candidate is rejected before physics.

### Acceptance criteria

- Physics validator rejects obviously unsafe placements.
- False-stable predictions become rare in compete-mode tests.
- Runtime supports top-K validation in the planner loop.

### Exit artifact

- `PhysicsValidator` service with risk features.

## Phase 6: Physics calibration against compete outcomes

### Objective

Make the local physics simulator conservative and useful for ranking placements.

### Build

- Calibration dataset from compete games.
- Prediction-vs-actual comparison tools.
- Parameter sweep and optimizer.
- Conservative parameter ensemble selection.
- Calibration report.

### Data to log

For each compete placement:

- Commanded pose.
- Local predicted settled pose.
- API settled pose.
- Per-box displacement.
- Tilt.
- Density before and after.
- Termination reason.
- Candidate score decomposition.

### Calibration metrics

- Median center-position error.
- 90th percentile center-position error.
- Orientation/tilt error.
- Displacement-event false negative rate.
- Collapse false negative rate.
- Candidate rank correlation.
- Final density prediction error.

### Acceptance criteria

- Simulator errs on the side of rejecting fragile placements.
- Collapse false negatives are close to zero on calibration data.
- Candidate ranking is good enough to filter unsafe/high-risk actions.

### Exit artifact

- Calibrated physics parameters and uncertainty model.

## Phase 7: Beam search planner

### Objective

Move beyond greedy placement by planning over likely futures.

### Build

- Beam search over candidate placements.
- Horizon-limited rollout.
- Fast geometric state clone/apply.
- Optional physics validation only at root and selected internal nodes.
- Future-box sampler.
- Tail-value heuristic.

### Default settings

```text
beam_width = 16
horizon = 8
root_candidate_count = 512
internal_candidate_count = 128
physics_top_k_root = 32
physics_top_k_internal = 4 to 8
rho = 0.35 initially
```

### Rollout value

```text
value =
    current_density_margin
  + sum(future_margin_rewards)
  - risk_penalties
  - void_penalties
  - roughness_penalties
```

### Future sequence handling

Because actual lookahead is not available, use:

- empirical public/dev box distribution,
- logged box pool distribution,
- synthetic adversarial bursts,
- random shuffles,
- repeated evaluation seeds.

### Acceptance criteria

- Improves IQM over greedy geometric planner on held-out local sequences.
- Does not increase collapse risk after physics validation.
- Produces stable decisions within runtime budget.

### Exit artifact

- `planner_35_beam` and initial `planner_70_beam` configs.

## Phase 8: Heuristic weight optimization

### Objective

Tune planner weights directly against IQM and collapse risk.

### Build

- Weight vector config.
- Batch evaluation script.
- CEM, CMA-ES, or Bayesian optimization loop.
- Fixed validation sequence sets.
- Ablation reports.

### Objective function

```text
fitness(weights) =
    IQM(density)
  - 5.0 * collapse_rate
  - 1.0 * max(0, baseline_bottom_quartile - new_bottom_quartile)
  - 0.5 * invalid_action_rate
```

### Tunable weights

- Density margin weight.
- Void penalty.
- Frontier roughness penalty.
- Unsupported fraction penalty.
- COM margin penalty.
- Bracing bonus.
- Thin-X orientation prior.
- Stop threshold.
- Physics-risk penalty.

### Acceptance criteria

- Tuned planner beats hand-tuned planner on held-out sequences.
- Improvement survives at least 3 independent random sequence sets.
- Bottom-quartile performance does not regress.

### Exit artifact

- Tuned configs for 35%, 50%, and 70% target-density regimes.

## Phase 9: Learning from search

### Objective

Train models that accelerate and improve the planner.

### Build

- Dataset generator from beam search.
- Candidate ranker.
- Value model.
- Collapse-risk classifier.
- Offline evaluation of model-pruned search.

### Training labels

For each state and candidate:

- candidate features,
- geometric score,
- physics outcome,
- rollout return,
- chosen-by-search label,
- final episode density,
- collapse or no collapse.

### Models

Candidate ranker:

```text
input: state features + candidate features
output: scalar action quality
loss: pairwise ranking loss or cross entropy over top candidates
```

Value model:

```text
input: state features + target rho
output: predicted final density or target-margin value
loss: Huber or MSE
```

Collapse-risk classifier:

```text
input: state features + candidate features + physics summary
output: probability of collapse or high displacement
loss: weighted binary cross entropy
```

### Feature representations

- Current box dimensions and weight.
- Candidate position and orientation.
- Candidate extents.
- Delta `max_x_reached`.
- Support fraction.
- COM margin.
- Contact/bracing counts.
- Height map crop.
- X-frontier map crop.
- Low-void map features.
- Step count and boxes remaining.

### Acceptance criteria

- Ranker preserves top planner actions while reducing candidate count.
- Value model improves beam search tail estimates.
- Risk classifier catches unstable actions missed by geometry.
- Model-pruned planner improves wall-clock performance without reducing IQM.

### Exit artifact

- Planner-integrated ranker, value model, and risk model.

## Phase 10: Optional constrained RL

### Objective

Use RL only after the planner and simulator exist, and only over generated candidate sets.

### Build

- Discrete action wrapper: choose candidate index from generated candidates.
- PPO/APPO training over candidate actions.
- Curriculum over target density `rho`.
- Safety masks from geometric and physics filters.
- Offline pretraining from search labels.

### Action space

Forbidden:

```text
raw continuous [x, y, z, quaternion]
```

Allowed:

```text
action = index into valid candidate list
```

### Reward

Use the same target-margin reward:

```text
r = normalized_r_margin - penalties
```

Curriculum:

```text
rho = 0.35 -> 0.45 -> 0.55 -> 0.60 -> 0.70
```

### Acceptance criteria

- RL policy beats or improves planner when used as a candidate ranker or pruning policy.
- RL does not increase collapse rate.
- RL is not deployed without planner and physics safety checks.

### Exit artifact

- Optional RL ranker/policy integrated as one planner component.

## Phase 11: 35% target release

### Objective

Freeze a reliable 35%+ IQM candidate agent.

### Build

- Conservative planner config at `rho = 0.35`.
- Full logging and replay.
- Stop policy enabled.
- Physics validation enabled for compete mode.
- Evaluation report.

### Evaluation protocol

Run:

- 1,000+ local simulated sequences.
- Dev-mode API smoke tests.
- Limited compete-mode calibration games.
- Fixed-seed regression tests.

Report:

- IQM density.
- Median density.
- Mean density.
- Bottom quartile.
- Collapse rate.
- Stop rate.
- Runtime per placement.
- Density by sequence length and box-size distribution.

### Acceptance criteria

- Simulated IQM comfortably exceeds 35%.
- Compete-mode samples do not reveal frequent physics failures.
- No invalid API calls.
- No unlogged decisions.

### Exit artifact

- `release_35` config and checkpoint bundle.

## Phase 12: 70% target development

### Objective

Improve from safe baseline to high-density wall-building behavior.

### Required upgrades

1. Wall-centric placement objective.
2. Stronger low-void backfilling.
3. Longer-horizon beam search.
4. Learned value model.
5. Learned candidate ranker.
6. Conservative physics-risk classifier.
7. Tuned stop policy.
8. Robust orientation strategy.

### Wall-centric objective

Favor orientations and placements that maximize cross-section fill per unit X depth:

```text
cross_section_efficiency = box_volume / x_thickness
```

Use only when stable. Thin-X orientations are high-value but high-risk if unsupported or unbraced.

### Better void control

Track:

- low void below 1.0 m,
- inaccessible cavities behind current front,
- vertical fissures in Y-Z wall cross-section,
- shelf discontinuities,
- future-slot quality.

### Search settings

```text
beam_width = 32 to 64
horizon = 10 to 20
root_candidate_count = 1000 to 3000
physics_top_k_root = 64
rho = 0.60 to 0.70
```

Use GPU acceleration for candidate scoring, voxel maps, and neural ranker inference.

### Acceptance criteria

- Simulated IQM approaches or exceeds 70% on held-out sequences.
- Collapse rate remains near zero.
- Bottom-quartile density is high enough that IQM is not dependent on lucky sequences.
- Compete-mode outcomes match simulator predictions well enough for deployment.

### Exit artifact

- `release_70_candidate` config and model bundle.

## Phase 13: Private-eval readiness and final hardening

### Objective

Make the agent reliable under one-shot held-out evaluation.

### Build

- Crash-safe runner.
- Resume-from-status support.
- Strict timeouts.
- Conservative fallback planner.
- Automatic stop when state becomes unsafe.
- Immutable run manifest.
- Replay export.

### Reliability gates

Before final/private run:

1. Freeze commit hash.
2. Freeze config.
3. Freeze model checkpoints.
4. Freeze physics calibration ensemble.
5. Run local regression suite.
6. Run dev API smoke test.
7. Verify API key and mode.
8. Verify no active stale games or stop them intentionally.
9. Verify logs are being written.
10. Verify no human-in-the-loop code paths.

### Runtime fallback hierarchy

```text
primary: learned-pruned beam planner + physics validation
fallback 1: deterministic beam planner + physics validation
fallback 2: conservative geometric planner
fallback 3: stop
```

### Acceptance criteria

- Any exception results in safe stop or controlled recovery, not undefined behavior.
- No placement is submitted without validation.
- Full replay is available for every sequence.

### Exit artifact

- Final one-command private-eval runner.

## Suggested execution order

### Fast path to 35% IQM

1. Phase 0: API harness.
2. Phase 1: canonical state.
3. Phase 2: deterministic geometric planner.
4. Phase 3: local simulator.
5. Phase 4: reward and metrics.
6. Phase 5: physics validator.
7. Phase 8: tune heuristics.
8. Phase 11: release 35.

### Path to 70% IQM

1. Finish all 35% fast-path phases.
2. Phase 6: physics calibration.
3. Phase 7: beam search.
4. Phase 8: tune against IQM.
5. Phase 9: train ranker, value, and risk models.
6. Phase 10: optional constrained RL.
7. Phase 12: high-density wall-building planner.
8. Phase 13: final hardening.

## Compute plan for H200/A100 resources

Use GPUs where they matter:

- Batch candidate scoring.
- Voxelization and void metrics.
- Parallel local rollouts.
- Physics validation if using Isaac/PhysX or custom CUDA kernels.
- Ranker/value/risk training.
- Hyperparameter search across many sequence batches.

Do not waste GPU time on raw RL before the candidate generator, simulator, and reward are correct.

Suggested workloads:

```text
CPU:
  API client, exact AABB checks, replay parsing, lightweight planner tests

GPU:
  batched map construction, candidate feature extraction, neural inference, search rollouts, physics ensembles, model training
```

## Risk register

### Risk: simulator does not match compete physics

Mitigation:

- Use API post-settlement states as source of truth.
- Calibrate with compete logs.
- Use conservative randomized physics ensembles.
- Prefer false rejection over false acceptance.

### Risk: planner improves mean density but hurts IQM

Mitigation:

- Tune against IQM and bottom quartile.
- Reject changes that increase collapse rate or lower bottom-quartile density.

### Risk: local greedy scoring creates future dead space

Mitigation:

- Add beam search.
- Add future-slot quality.
- Train value model from longer rollouts.

### Risk: thin-X high-density orientations collapse

Mitigation:

- Require high support fraction.
- Require COM margin.
- Require bracing from wall/neighbor/floor.
- Physics-validate under perturbations.

### Risk: compete API rate limit slows calibration

Mitigation:

- Use dev/local for bulk testing.
- Spend compete games only on calibration and final validation.
- Maximize information logged per compete placement.

### Risk: final private run crashes

Mitigation:

- Build crash-safe runner.
- Use conservative fallback hierarchy.
- Test restart from `/status`.
- Keep stop as final fallback.

## Definition of done

### 35% milestone

- IQM density is consistently above 35% in local held-out simulation.
- Compete samples do not show frequent collapse.
- Stop policy prevents catastrophic tail games.
- Replays and logs are complete.

### 70% milestone

- Simulated IQM is near or above 70% on robust held-out distributions.
- Physics-calibrated risk is low.
- Bottom quartile is strong enough to support IQM.
- High-density placements are wall-like, stable, and backfill low voids.
- Final runner is deterministic, logged, crash-safe, and fully automated.

## Source links

- Challenge page: https://dexterity.ai/challenge
- Foresight evals: https://dexterity.ai/blog/foresight-evals
- Foresight overview: https://dexterity.ai/blog/foresight
- NVIDIA acceleration: https://dexterity.ai/blog/nvidia-acceleration
- Why Physical AI is hard: https://dexterity.ai/blog/why-physical-ai-is-hard
