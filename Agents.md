# AGENTS.md

## Project

Dexterity Foresight API Challenge packing agent.

The objective is to build an automated agent that packs one incoming box at a time into a truck segment and maximizes interquartile mean (IQM) packing density. The immediate target is 35% IQM density. The main target is 70% IQM density.

This project should not be implemented as raw continuous-action reinforcement learning. The primary architecture is a constrained online 3D packing planner with an API-compatible simulator, physics validation, risk-aware reward design, and learned ranking/value models used to prune and improve search.

## Challenge constants

Truck segment:

- X depth: 2.0 m
- Y width: 2.6 m
- Z height: 2.75 m
- Cross-section area W * H = 2.6 * 2.75 = 7.15 m^2

Coordinate system:

- Origin is front-bottom-left of the truck.
- X is loading depth, front to back.
- Y is width, left to right.
- Z is height, bottom to top.
- API positions are box centers.
- API orientations are quaternions in [w, x, y, z] format.

Score:

```text
density = sum(placed_box_volumes) / (max_x_reached * truck_width * truck_height)
```

Termination:

- `unstable`: 3 or more boxes displaced by more than 10 cm after a placement.
- `player_stop`: agent calls stop.
- Private evaluation has no retries; a crash, disconnect, or collapse score stands.

## Operating principles

1. Optimize density by controlling `max_x_reached`, not by greedily filling floor area.
2. Treat every placement as irreversible.
3. Prefer conservative stable placements over high-density placements with nontrivial collapse risk.
4. Always rebase planning on post-settlement `placed_boxes` returned by the API.
5. Use learned models only inside a bounded planner. Do not allow a neural policy to emit unconstrained poses directly.
6. Use stop as a first-class action when the risk-adjusted expected value of continuing is negative.
7. Select policies by simulated IQM and bottom-quartile behavior, not by mean density.
8. Log every decision and preserve replayability.

## Core reward design

All planning and learning should use target-density margin as the central reward.

For target density `rho`:

```text
margin(s, rho) = placed_volume(s) - rho * truck_width * truck_height * max_x_reached(s)
```

For a candidate action that places box `b`:

```text
r_margin = volume(b) - rho * 7.15 * max(0, new_max_x - old_max_x)
```

Use `rho = 0.35` for the immediate target, then curriculum through 0.45, 0.55, 0.60, and 0.70.

Full action score:

```text
score(a) =
    + w_density * r_margin
    - w_void    * trapped_low_void
    - w_rough   * frontier_roughness
    - w_support * unsupported_fraction
    - w_tilt    * predicted_tilt
    - w_shift   * predicted_displacement
    - w_risk    * collapse_probability
    + w_brace   * wall_neighbor_contact_bonus
    + w_future  * future_slot_quality
```

Hard rule: any action with material collapse risk should be rejected, regardless of raw density gain.

## System architecture

```text
Challenge API Client
  -> Canonical State Builder
  -> Candidate Generator
  -> Geometric Validator and Scorer
  -> Physics Validator
  -> Beam Search / MCTS Planner
  -> Stop-or-Place Decision
  -> Logger and Replay Store
```

Learning components are optional accelerators:

```text
Replay Store
  -> Search-generated labels
  -> Candidate Ranker
  -> Value Model
  -> Collapse-Risk Classifier
  -> Planner Pruning and Tail-Value Estimation
```

## Agent roles

### 1. Orchestrator Agent

Owns the end-to-end game loop.

Responsibilities:

- Start, resume, and stop games.
- Enforce the one-current-box rule.
- Route state through the planner.
- Enforce timeout, retry, and crash-safety behavior.
- Ensure only automated actions are submitted.
- Use stop when no safe placement remains.

Inputs:

- API key and mode.
- Current API state.
- Planner output.

Outputs:

- `/place` or `/stop` API request.
- Step-level logs.

Acceptance criteria:

- Can complete dev-mode games without protocol errors.
- Never submits a stale `box_id`.
- Never assumes commanded state equals settled state.
- Can recover from process restart using `/status` or local replay.

### 2. API Client Agent

Owns all communication with Dexterity's REST API.

Responsibilities:

- Implement `start`, `place`, `status`, `stop`, `my_games`, and health checks.
- Normalize responses into typed internal objects.
- Handle 400, 401, 404, 422, 429, and transient failures.
- Respect compete-mode limits and max concurrent games.
- Persist raw request and response JSON.

Acceptance criteria:

- No silent API failures.
- Every request/response is replayable.
- No compete game is started unless configured intentionally.

### 3. Canonical State Builder Agent

Converts API state into exact planning state.

Responsibilities:

- Build AABBs from settled box poses.
- Maintain placed volume, `max_x_reached`, density, and boxes remaining.
- Maintain support graph.
- Maintain occupancy, height, and frontier maps.
- Detect API-settlement shifts relative to local prediction.

State representation:

- Exact list of boxes with dimensions, mass/weight, pose, and AABB.
- Support graph: support edges and contact area estimates.
- 2D height map over X-Y.
- X-frontier map over Y-Z.
- Coarse 3D occupancy grid for void estimation.

Acceptance criteria:

- Computes density within numerical tolerance of API density.
- Flags invalid or inconsistent states.
- Can serialize and deserialize states losslessly.

### 4. Candidate Generator Agent

Produces bounded candidate placements for the current box.

Responsibilities:

- Enumerate the 6 axis-aligned orientations.
- Generate extreme-point candidates.
- Generate gravity-drop candidates.
- Generate wall-fill candidates that minimize X thickness when stable.
- Generate low-void backfill candidates.
- Deduplicate candidates.

Reject candidates that:

- Exceed truck bounds.
- Intersect existing boxes.
- Require nonphysical floating support.
- Extend `max_x_reached` beyond the truck depth.
- Have impossible center position or degenerate quaternion.

Acceptance criteria:

- Returns candidates in under the configured latency budget.
- Includes obvious floor and wall placements.
- Produces enough diversity for search without exploding candidate count.

### 5. Geometric Validator and Scorer Agent

Fast deterministic filter before physics.

Responsibilities:

- Exact collision checks for axis-aligned boxes.
- Bounds checks.
- Support-fraction calculation.
- Center-of-mass support margin.
- Trapped-low-void estimation.
- Frontier roughness estimation.
- Target-margin scoring.

Recommended hard filters:

- Floor placement is always support-valid if in bounds and collision-free.
- Stacked placement requires high footprint support, normally >= 0.90.
- Center of mass projection must lie inside the support polygon with margin.
- Tall/thin placements require bracing from floor, wall, or neighbors.

Acceptance criteria:

- Zero false accepts for simple collisions.
- Produces stable candidate ranking on repeated runs.
- Can run thousands of candidate checks per second.

### 6. Physics Simulator Agent

Builds and maintains an API-compatible local physics simulator.

Responsibilities:

- Simulate rigid cuboid placement, gravity, contact, friction, and settlement.
- Return post-settlement poses in the same semantic form as the API.
- Estimate previous-box displacement after a candidate placement.
- Predict `unstable` termination.
- Randomize physics parameters for robustness.

Recommended backends:

- Isaac/PhysX for large-scale GPU-parallel validation.
- MuJoCo for high-quality contact validation and calibration.
- PyBullet only for quick prototyping and sanity checks.
- NVIDIA Warp or custom CUDA kernels for geometric acceleration, voxelization, and candidate scoring.

Acceptance criteria:

- Settled-pose predictions are conservative.
- Collapse false negatives are near zero.
- Candidate ranking correlates with compete-mode outcomes.
- Simulator can evaluate top-K candidates within the runtime budget.

### 7. Simulator Calibration Agent

Fits local simulation behavior to challenge outcomes.

Responsibilities:

- Compare local predictions against compete-mode post-settlement states.
- Tune friction, contact offsets, restitution, damping, solver iterations, and sleep thresholds.
- Track pose error, tilt error, displacement-event precision/recall, and density error.
- Maintain conservative parameter ensembles.

Acceptance criteria:

- Median center-position error is low enough for next-step planning.
- False-stable predictions are rare.
- Robust candidates survive randomized parameter sweeps.

### 8. Planner Agent

Chooses the final action.

Responsibilities:

- Rank geometrically valid candidates.
- Physics-validate top-K candidates.
- Run beam search or MCTS over candidate placements.
- Sample future boxes from an empirical distribution when needed.
- Use value model for tail estimates when available.
- Decide whether to place or stop.

Default planner:

```text
beam_width = 16
horizon = 8
candidate_pool = 256 to 2000
physics_top_k = 16 to 64
rho = 0.35 initially, then curriculum upward
```

Decision rule:

```text
choose argmax risk_adjusted_value(action)
stop if max risk_adjusted_value(action) < current_value - epsilon
```

Acceptance criteria:

- Beats deterministic DBLF baseline in dev simulation.
- Improves IQM, not only mean density.
- Avoids known unstable placements.

### 9. Learning Agent

Uses data to accelerate and improve planning. It does not replace the planner.

Responsibilities:

- Train candidate ranker from search-generated labels.
- Train value model from simulated rollouts.
- Train collapse-risk classifier from physics outcomes.
- Optionally train discrete-action PPO/APPO over generated candidate sets.

Forbidden:

- Raw continuous-action policy that emits unconstrained `[x, y, z, q]` as the final action.
- Training solely on final density without target-margin shaping.
- Selecting models by mean score while ignoring collapse rate.

Acceptance criteria:

- Reduces candidate count with minimal loss in planner quality.
- Improves bottom-quartile simulated density.
- Does not increase collapse rate.

### 10. Evaluation Agent

Runs repeatable offline, dev, and compete evaluations.

Responsibilities:

- Compute IQM, median, mean, bottom quartile, collapse rate, stop rate, density distribution, and confidence intervals.
- Run ablations by planner, reward weights, physics filters, and model checkpoints.
- Maintain public-leaderboard hygiene: most recent 50 compete games matter.
- Protect private-eval readiness by testing crash safety and replay capture.

Acceptance criteria:

- Every reported score has a run manifest.
- Evaluation distinguishes mean improvement from IQM improvement.
- Bottom-quartile regressions block deployment.

### 11. Deployment Agent

Owns the final run configuration.

Responsibilities:

- Freeze code, config, model checkpoints, and simulator calibration.
- Run smoke tests before compete/private play.
- Enforce max 2 in-progress games.
- Enforce conservative stop policy.
- Write full replay artifacts.

Acceptance criteria:

- One-command run in dev and compete modes.
- No manual teleoperation or human-in-the-loop decisions.
- Crash recovery and logging are tested.

### 12. Research and Company-Knowledge Agent

Looks for relevant prior art and internal/contextual knowledge when available.

Responsibilities:

- Search connected company knowledge bases, meeting notes, or design docs if such sources are enabled.
- Look specifically for simulator calibration, Foresight-like world models, online bin packing, stability metrics, and prior challenge attempts.
- Convert findings into concrete code tasks or experiments.
- Preserve citations or source links in research notes.

Acceptance criteria:

- Research claims are sourced.
- New ideas are turned into experiments with measurable success criteria.
- No private or unsourced assumptions are embedded into production code.

## Repository structure

Recommended layout:

```text
.
├── Agents.md
├── README.md
├── configs/
│   ├── dev.yaml
│   ├── compete.yaml
│   ├── planner_35.yaml
│   ├── planner_70.yaml
│   └── physics_ensemble.yaml
├── src/
│   ├── api/
│   ├── state/
│   ├── geometry/
│   ├── sim/
│   ├── planner/
│   ├── learning/
│   ├── evaluation/
│   └── logging/
├── scripts/
│   ├── run_dev_game.py
│   ├── run_compete_game.py
│   ├── replay_game.py
│   ├── calibrate_physics.py
│   ├── eval_offline.py
│   └── train_ranker.py
├── tests/
├── data/
│   ├── raw_api/
│   ├── replays/
│   ├── simulated/
│   └── checkpoints/
└── docs/
    ├── implementation_plan.md
    ├── reward_design.md
    ├── simulator_design.md
    └── evaluation_protocol.md
```

## Logging contract

Every step must log:

```json
{
  "game_id": "string",
  "mode": "dev_or_compete_or_local",
  "step": 0,
  "box_id": "string",
  "box_dimensions": [0.0, 0.0, 0.0],
  "box_weight": 0.0,
  "old_density": 0.0,
  "new_density": 0.0,
  "old_max_x": 0.0,
  "new_max_x": 0.0,
  "candidate_count": 0,
  "physics_validated_count": 0,
  "chosen_candidate_rank": 0,
  "chosen_position": [0.0, 0.0, 0.0],
  "chosen_orientation_wxyz": [1.0, 0.0, 0.0, 0.0],
  "predicted_density": 0.0,
  "actual_density": 0.0,
  "predicted_collapse_probability": 0.0,
  "support_fraction": 0.0,
  "trapped_low_void": 0.0,
  "frontier_roughness": 0.0,
  "termination_reason": null
}
```

## Test requirements

Minimum tests before compete mode:

- API schema tests.
- Quaternion/orientation tests for all 6 orientations.
- AABB collision tests.
- Bounds tests.
- Density formula tests.
- Extreme-point candidate tests.
- Support-fraction tests.
- Stop-policy tests.
- Replay determinism tests.
- Planner regression tests on fixed synthetic sequences.
- Physics smoke tests for floor, stack, unsupported, and collision cases.

## Deployment gates

A build cannot be used for compete/private play unless all are true:

1. Dev-mode game completes without API errors.
2. Offline local simulation beats the previous best IQM on held-out simulated sequences.
3. Collapse rate is below configured threshold.
4. Bottom-quartile density does not regress.
5. Stop policy is enabled.
6. Replay logging is enabled.
7. Config and commit hash are frozen.
8. The planner never uses human teleoperation or manual placement edits.

## Source links

- Challenge page: https://dexterity.ai/challenge
- Foresight evals: https://dexterity.ai/blog/foresight-evals
- Foresight overview: https://dexterity.ai/blog/foresight
- NVIDIA acceleration: https://dexterity.ai/blog/nvidia-acceleration
- Why Physical AI is hard: https://dexterity.ai/blog/why-physical-ai-is-hard
