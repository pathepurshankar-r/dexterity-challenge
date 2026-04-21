# Evaluating the GOPT-based Phase 6 – 9 Plan

An independent read of the proposal (`Solution B — Revised Phase Plan`),
the referenced paper ([arXiv 2409.05344](https://arxiv.org/abs/2409.05344)),
and the upstream repo ([GOPT on GitHub](https://github.com/Xiong5Heng/GOPT)),
against what we actually learned running Phase 5 this week.

**TL;DR.** The proposal is **a strong foundation**, much better than building
a transformer-based RL agent from scratch. EMS is almost identical to our
Extreme-Points, cross-attention between candidates and items is structurally
right, and Masked PPO + the paper's hyperparameters are published and known
to converge.

But the proposal **underestimates the adaptation effort** in three places,
and **overstates the expected IQM lift** given what we observed in compete.
With specific modifications below, a realistic compete IQM projection is
**0.45 – 0.60** (vs. the proposal's 55 – 65 %). Reaching 0.70 is possible
but needs two additions the proposal doesn't call out: a `max_x` penalty in
the reward, and imitation-learning warm-start from DBLF.

---

## What GOPT actually is (verified)

From the repo's `cfg/config.yaml` and `model.py`:

| Component | GOPT value |
|---|---|
| Container | cube 10 × 10 × 10 (discrete grid) |
| Scheme | EMS (Empty Maximal Spaces) |
| Candidate placements / step | 80 – 100 |
| Orientations per candidate | **2** |
| Action space | 2 × 100 = 200 (flat index) |
| Action masking | pairwise mask reshaped `(batch, -1, 2)` in `ActorHead` |
| Heightmap obs | `(batch, 1, L, W)` |
| Item obs | `(batch, 2, 3)` — 2 orientations, 3 dims |
| Placement obs | `(batch, k, 6)` for EMS |
| Transformer | embed 128, 1 head, 3 layers, dropout 0 |
| Attention blocks per encoder | 4 (item self-attn, place self-attn, cross place→item, cross item→place) |
| PPO clip | 0.3 |
| GAE λ / γ | 0.96 / 1.0 (**undiscounted**) |
| Entropy coef | 0.001 |
| LR | 7e-5 (Adam ε 1e-5) with linear decay |
| Parallel envs | 128 |
| Rollout | 40 000 steps / epoch |
| Training length | 1 000 epochs = **40 M total env steps** |
| Last 200 epochs | fine-tuning phase |
| Reward (from paper) | per-step `l·w·h / (L·W·H)` volume fraction |
| License | **academic-use only** |
| Python / torch | 3.9 / 2.1.0 + CUDA 12.1 (tested on Ubuntu 20.04) |
| Vendored Tianshou | yes, in `tianshou/` (no version pinned in repo visibly) |
| Checkpoints shipped | **none** — train from scratch |

## What's right about the proposal

1. **Forking not rebuilding.** GOPT took ~12 months of a PhD + published
   numbers. Our rebuild from scratch takes the same time. Using `git
   subtree` to vendor it (rather than submodule) matches the proposal's
   call to modify the code.
2. **EMS → EP correspondence.** EMS is the continuous-space cousin of
   the Extreme-Points we already implemented. Mapping our EP set to
   EMS-shaped observations is almost mechanical — we already have the
   candidate list and AABB; just drop them into the `(batch, k, 6)`
   tensor GOPT expects.
3. **Cross-attention is the right expressiveness.** Our Phase 4
   additive scorer with weighted features can't represent "this
   placement fits *this particular box* well." Transformer cross-
   attention between candidates and items does exactly that. It's why
   Attend2Pack and GOPT are state-of-the-art — not the PPO part.
4. **Masked PPO + Tianshou vendor.** Masking is subtle to do right;
   using the reference code saves us from our own bugs in
   `pairwise_mask`. Not just convenience — correctness.
5. **Per-step `Δdensity` reward.** The proposal's choice of
   `r_t = density(after) - density(before)` is better than GOPT's
   volume-fraction reward for our density formula. Good call.

## What needs to be fixed before Phase 6 start

### 1. Orientation extension isn't a shape change. It's model surgery.

The proposal says "item input shape changes from (2, 3) to (6, 3)."
That's necessary but not sufficient. `ActorHead` produces logits of
size `2 · k_placement` and does `mask.reshape(batch, -1, 2)` in three
places. Every one of those `2`s becomes a `6`. The pairwise-mask
construction (`mycollector.py` + `model.py`) also hard-codes it.

Estimate: ~8 – 12 hours of careful surgery + a pass of end-to-end
sanity runs with random policies to confirm the action index
translation is correct. Non-trivial because if masking is off by one,
the policy learns to pick invalid placements silently and training
plateaus without error.

**Mitigation option that sidesteps the surgery entirely**: keep GOPT's
2-orientation model, but treat each of our 6 orientations as a
*separate logical EMS slot*. Feed `(batch, k, 2, 3)` → flatten to
`(batch, 6·k, 2, 3)` with the first 2-orientation dim being a
[identity, 180° flip around the chosen axis] pair. Action space becomes
`2 · (6k)` = `12k` — larger but their model handles it. No internal
code change. Downside: redundant capacity (the model has to learn that
all 6 "orientations" should be considered equally).

**Recommendation**: do the surgery, keep it clean. Two days of work,
documented, well-tested. The sidestep hurts sample efficiency too much.

### 2. Container geometry and CNN dimensions are mismatched

GOPT's `(1, 10, 10)` heightmap with small conv filters assumes a
container an order of magnitude smaller than our `(1, 100, 130)`. The
proposal doesn't address this beyond a mention of dropping to
`80 × 104`. Two routes:

- **Keep their CNN, scale our input down.** Resize our heightmap from
  `100 × 130` to `10 × 13` by max-pool or bilinear resampling. Lossy
  (a box occupying 10 × 10 cm → less than one cell); we'd lose
  sub-cell placement precision but maybe not enough to matter for
  choosing between candidates.
- **Modify their CNN for larger inputs.** Add a couple of conv layers
  at the front with stride 2 or 4, mapping `(1, 100, 130)` down to
  `(C, 10, 13)` before their existing encoder takes over. This is
  ~50 lines of PyTorch.

**Recommendation**: modify the CNN (option 2). Keeping the full-
resolution heightmap is worth the few extra parameters, especially
because the `max_x` signal we care about lives in the depth dimension
and aggressive pooling would smear it.

### 3. Physics gap is not addressed

The proposal's Phase 9 notes "expect 3 – 5 point density drop from
sim due to settle-shift and unstable terminations" and suggests
"tighten the support threshold if unstable rate exceeds 15 %." This
massively understates the issue we measured:

- Compete → dev density delta is **~70 points**, not 3 – 5 (compete
  DBLF 0.13, dev DBLF 0.82).
- Every third `/place` shifts boxes > 1 cm in x. Our `max_x_reached`
  sprawled to 2.05 m (full truck depth) by placement 87 despite DBLF
  sending placements at the front wall.
- The `unstable` rate in our Phase-5 batch was **50 %**, not 15 %.

These aren't tuning issues — the sim GOPT trains against doesn't
model any of this. The policy will learn to be density-optimal in a
universe that doesn't exist.

**Specific fix 1 — `max_x` penalty in the reward**:
```python
def step_reward(state_before, state_after, lam=20.0):
    dd = dexterity_density(state_after) - dexterity_density(state_before)
    dmx = state_after.max_x - state_before.max_x          # always ≥ 0
    return dd - lam * dmx
```
`λ = 20` means growing `max_x` by 1 cm costs 0.20 units of reward —
roughly equivalent to the volume reward for a 0.3 × 0.3 × 0.3 m box.
Directly teaches the policy to not extend the pack front.

**Specific fix 2 — stochastic settle in the training sim**:
Extend `src/sim/simulator.py::apply_placement` with an optional
`settle_noise` parameter: after accepting a placement, perturb its
`(x, y, z)` and orientation by a small random amount drawn from a
distribution estimated from compete-mode `placed_boxes` deltas. Train
the policy to be robust to this. This is the "domain randomization"
technique from sim-to-real robot learning; it's the standard answer.

**Specific fix 3 — tighten stability threshold and model cascades**:
Extend `src/sim/stability.py` with a Monte-Carlo cascade test: after
placing, simulate k random small perturbations and see if any one
causes > 3 boxes to shift. Reject placements that fail. Expensive
(~30 ms/placement) but only used during training, not inference.

### 4. The 40 M step training budget assumes a matched distribution

GOPT's 76 % utilization is on 10 × 10 × 10 uniform-ish box sampling.
Our Dexterity truck is `2.0 × 2.6 × 2.75 m` (aspect ratio matters for
attention), and our box distribution (from 6 dev logs) is
`mean 0.315 m ± 0.120 m`, biased toward cubic-ish shapes. The
proposal correctly says to scrape the empirical distribution — good —
but doesn't budget extra training time for the domain shift.

**Recommendation**: expect 40 M steps to be enough for the architecture
to converge, **plus** 5 – 10 M additional fine-tuning steps on a
slightly perturbed version of our empirical box distribution. Budget
60 M steps on the cluster.

### 5. Tianshou vendor compatibility is a real risk

GOPT targets Python 3.9 + torch 2.1 on Ubuntu 20.04 (per repo).
Explorer's current default compiler / CUDA may differ. The vendored
Tianshou is modified, so we can't just `pip install tianshou`. If the
vendor pins to a torch API that changed in 2.3 or 2.4, we're patching
it.

**Mitigation**: Phase 6 should include a 1-hour job that clones the
vendor, runs `python ts_train.py --config cfg/config.yaml` with their
default settings, trains for 10 k steps, and confirms loss goes down.
If it doesn't, we know the vendor is broken before we invest.

### 6. The proposal doesn't use DBLF's 82 % as a warm-start

PPO from scratch on 40 M steps with no warm-start burns cluster time
learning things DBLF already knows (put boxes low first, anchor against
the front wall). Behavior cloning (BC) from DBLF for 1 – 2 M steps
before PPO typically saves 5 – 10 M PPO steps.

**Recommendation**: add a pre-Phase 7 step — `phase7a_bc.py`. Run
DBLF on our empirical box distribution in the local sim, collect
10 000 `(obs, action)` pairs, train the policy head with cross-entropy
on these. Initialize PPO from this warm-started weight. Cheap
(~30 min on CPU) and highly effective.

### 7. `/stop` as a learned classifier — keep it, but implementation detail

The proposal calls for a `/stop` wrapper that stops if density drops
> 3 points from peak over 5 placements, OR if predicted Δdensity < −0.5.
**Keep it. Extend it.** Also stop if:
- `/place` wall time exceeds 8 s (approaching server queueing cliff).
- `/place` has been retried-by-network-library `n` times (heuristic
  for "server is unhappy").

Simpler than training a separate classifier, and directly addresses the
mid-game server issues we actually observed.

---

## Honest IQM projection with these modifications applied

| Agent | Sim density | Compete IQM |
|---|---|---|
| Phase 4 heuristic (current) | 0.82 dev / ~0.17 compete | 0.130 |
| GOPT unmodified (speculative) | 0.60 – 0.70 sim | **risk of plateau ~0.25 – 0.35** in compete |
| GOPT + max_x penalty | 0.60 – 0.70 sim | **0.35 – 0.50** |
| GOPT + max_x + stochastic settle | 0.55 – 0.65 sim (realistic sim drops it) | **0.45 – 0.60** |
| GOPT + max_x + stochastic settle + BC warm-start + smart /stop | 0.55 – 0.65 sim | **0.55 – 0.68** |
| Hybrid (α-mix with heuristic) | 0.58 – 0.68 | **0.58 – 0.72** |

The proposal's quoted 55 – 65 % is the middle of the range **only if**
our modifications are all in place. Without them, the compete-mode
physics gap will pull the actual IQM down 15 – 25 points.

**Reaching 0.70 is plausible** but not the likely outcome. A fair over/
under bet would be **0.60 compete IQM** with the hybrid + modifications.
Anything beyond 0.70 probably needs MCTS at inference time (the
proposal's "optional Phase 8b" equivalent from the original plan).

---

## Concrete Phase-6 execution order (my adjusted version)

1. **Phase 6a — validation sprint** (4 h local). Clone GOPT via `git
   subtree`. Run their `ts_train.py` with default config for 10 000
   steps on a throwaway dataset. Confirm vendored Tianshou works with
   our Python / torch. **Gate**: loss trends downward.
2. **Phase 6b — adapter skeleton** (6 h local). Write
   `src/rl/gopt_adapter/env.py` wrapping `SimState` as a Gymnasium env
   with the GOPT observation shape. Use 2 orientations only (sidestep
   the surgery for now). `box_sampler.py` uses scraped box
   distribution. Random-policy smoke: 100 episodes, no crashes.
3. **Phase 6c — reward with `max_x`** (2 h). `reward.py` implements the
   `Δdensity − λ · Δmax_x` formula with `λ = 20` and `−2` unstable
   penalty. Unit tests on 5 hand-built states.
4. **Phase 6d — stochastic settle** (4 h). Extend `apply_placement` to
   support `settle_noise_sigma`. Empirically estimate σ from our Phase
   5 log `placed_boxes` deltas.
5. **Phase 6e — 6-orientation surgery** (8 – 12 h). Modify `model.py`,
   `ActorHead`, pairwise mask construction. Unit tests confirm action
   index → (EMS, orientation) round-trip.
6. **Phase 6f — BC warm-start** (3 h). `phase6f_bc.py` collects DBLF
   trajectories on the empirical distribution, trains policy head with
   CE on 10 000 pairs. **Gate**: BC-warm-started random-policy eval
   density > 0.40 on 100 sim episodes.

Total Phase 6 work: ~27 – 33 h, ~4 – 5 focused days. Phase 7 (local
100 k PPO sanity) and Phase 8 (cluster 40 – 60 M steps) follow the
proposal's structure with the `max_x` reward.

---

## Final verdict

**Use the GOPT foundation. Apply the six specific modifications above.**
The proposal is directionally right but needs the `max_x` penalty,
stochastic settle, BC warm-start, and proper orientation surgery to
deliver on its IQM claim. Even with all modifications the 0.70 target
is aggressive — 0.60 is the median projection, 0.70 the optimistic
tail. If the top-5 private evaluation on April 28 requires ≥ 0.70 to
win, plan for MCTS-at-inference as a stretch rung.

If Phase 6a (1-day vendor validation) fails — Tianshou incompatibility,
broken training — pivot back to a from-scratch stable-baselines3 +
custom masking implementation. We have most of the components (sim,
candidate generator, scorer features) already built. The RL training
loop itself is the only piece we'd be on our own for, and it's a known
quantity.
