# Phases 0 – 4: Design, Rationale, and What We Learned

This document walks through the first five build phases of the Dexterity
Foresight Packing Challenge solution: what was built, why each choice was
made, how the algorithms work, and what the measurements told us. The
phases build on each other — later phases lean on invariants established
earlier — so the sequence matters.

Throughout, "the API" means `https://dexterity.ai/challenge/api`. "The
simulator" or "the sim" means our local Python re-implementation of dev-
mode API behaviour (see Phase 2).

---

## Problem recap

* Truck interior: `2.0 m (depth, x) × 2.6 m (width, y) × 2.75 m (height, z)`.
* The API hands you boxes one at a time; for each you send
  `position = [x, y, z]` (the **centre** of the box, not a corner) and
  `orientation_wxyz` (a quaternion).
* Score is `density = sum(box_volumes) / (max_x_reached × 2.6 × 2.75)`. The
  denominator uses how far forward you've reached, not the full truck
  depth — a single lazy box at `x = 1.8 m` poisons the denominator.
* Dev mode skips physics, unlimited. Compete mode runs physics, limited
  to 50 games/day, with 2 concurrent max per key. Games terminate as
  `unstable` if 3+ boxes displace > 10 cm after a placement.

We are aiming for 50 – 60 % IQM over 50 compete games. Getting there
requires a packing policy that is both *dense* (low wasted volume, walls
built flush, not sprawling) and *stable* (no cantilevers the physics
engine will reject).

---

## Why heuristic + RL, not pure end-to-end RL

Packing is a sequential decision problem, and it's tempting to throw RL
at it directly. We didn't, on purpose:

* **Action space.** A continuous `(x, y, z)` action is 3 floats, but the
  useful actions live on a discrete sub-manifold (corners of existing
  boxes, axis-aligned orientations). RL over raw continuous coordinates
  has to rediscover this structure from scratch — millions of steps of
  reward-sparse exploration just to learn that "place on a box's top
  corner" is where signal lives.
* **Reward sparsity.** Terminal density is one scalar at the end of a
  50 – 400-step episode. Per-placement shaping is possible, but it biases
  early exploration in ways that are hard to remove later.
* **Budget.** The compete API allows 50 games/day. Debugging RL against
  the live API burns that budget on trivial failures.

The established approach in 3D bin-packing research (Attend2Pack, PackIt,
Zhao et al.'s EP+PPO work) is: keep a hand-written **candidate generator**
(Extreme-Points), keep a **scorer**, and *learn the scorer* via PPO on a
local simulator. This is what our plan builds toward. Phases 0 – 4 stand
up the non-learned half; Phases 6 – 8 will replace the scorer with a
value head.

---

## Phase 0 — Repo scaffold

### What

Directory layout, Python project, dependency manifest, ignore rules, a
smoke test that proves the package tree is importable under pytest.

### Why

The shape of the repo is the shape of the work. Every later phase lands
in a predictable place, dependencies are pinned via `uv.lock`, and
nothing sensitive leaks into git on day one.

### How

* **`pyproject.toml` with `uv`.** Python 3.11+ with a small runtime set
  (`requests`, `numpy`, `pyyaml`, `python-dotenv`, `tqdm`), and optional
  extras for `rl` (torch, gymnasium, wandb), `viz` (matplotlib, pandas,
  jupyter), and `dev` (pytest family, responses). `uv` gives us a
  reproducible lockfile and fast installs — both useful on the Explorer
  cluster later.
* **`.gitignore` from commit 1.** `.env`, `logs/`, `checkpoints/`,
  `wandb/`, `.venv/`, the standard Python cruft. `.env` ignored *before*
  the first commit, so the API key never lands in the repo.
* **`src/` layout with `pythonpath = ["."]` in pytest.** Tests import
  as `from src.api.client import DexterityClient` — no build backend,
  no editable install, just a directory on the path.
* **`configs/heuristic.yaml` + `configs/rl.yaml`** as stubs. Weights
  and hyperparameters live here, not sprinkled through code.

### What we learned

Nothing dramatic, by design. The only subtle decision was the
strict-inside cell convention (Phase 2) — but Phase 0 doesn't need to
know about it yet.

---

## Phase 1 — API client, game logger, naive agent

### What

* `src/api/client.py`: `DexterityClient` wrapping `/health`, `/start`,
  `/place`, `/status`, `/stop`, `/my-games`. 5xx retry with exponential
  backoff, typed exceptions for the documented 4xx codes.
* `src/api/logging.py`: `GameLogger` writing JSONL per game.
* `src/run/play_heuristic.py`: entrypoint that picks an agent (naive,
  DBLF, scorer) and runs it against the live API.
* `src/heuristic/naive.py`: a row-by-row floor placer, no rotation —
  purely to verify plumbing.

### Why

The REST client is the boundary between everything else and the
outside world. If it's brittle, every later phase inherits the
brittleness. Three specific design points:

1. **Auth is in the request body, not a header.** The docs say so; we
   probed it with curl (401 with query param, 422 "missing body field"
   with `X-API-Key` header). POST endpoints carry `api_key` in JSON;
   GETs take it as a query param.
2. **Typed exceptions.** The plan flagged 400/401/404/422/429 as
   distinct failure modes. Mapping them to `InvalidBoxId`, `InvalidAPIKey`,
   `GameNotFound`, `ValidationError`, `RateLimited` means the calling
   code can catch specifically and react specifically — important later
   for `/stop`-stragglers, for retry-after-429, for distinguishing a bad
   placement from an expired game.
3. **Logging on by default.** JSONL isn't pretty, but it's append-safe
   (no JSON object balance to maintain), line-parseable (one event per
   line), and survives mid-game crashes. When Phase 2 parity tests
   needed to replay dev-mode games, the logger's output *was* the
   replay source — no separate recording step.

### How

Key snippets (paraphrased):

```python
class DexterityClient:
    def _request(self, method, path, *, json=None, params=None):
        for attempt in range(self.max_retries + 1):
            resp = self.session.request(method, url, json=json, params=params)
            if resp.status_code in {500, 502, 503, 504} and attempt < max:
                time.sleep(2 ** attempt)
                continue
            if 200 <= resp.status_code < 300:
                return resp.json()
            self._raise_for_status(resp)   # -> typed exception

    def start(self, mode="compete"):
        return self._request("POST", "/start",
                             json={"api_key": self.api_key, "mode": mode})

    def stop_all_in_progress(self):
        info = self.my_games(status="in_progress")
        for g in info.get("games", []):
            self.stop(g["game_id"])        # fire and forget
```

The `_raise_for_status` step unwraps the FastAPI error envelope:

```
{"detail": {"error": "invalid_api_key", "message": "..."}}   # business errors
{"detail": [{"type": "missing", "loc": [...], "msg": "..."}]}   # 422 validation
```

We discovered this shape empirically — my first cut assumed
`{"error": ..., "message": ...}` at top level and lost messages like
`"API key is missing or invalid"`. The fixed parser handles both shapes.

The naive agent's purpose is to fail predictably: it maintains a cursor
`(x, y, row_max_length)`, advances `y` by each box's width, wraps to a
new row when the truck width is exhausted (x bumps by the max length
seen in the current row). Expected density 3 – 8 %; measured 5.6 – 6.7 %
on 5 dev-mode games. That's the green light that `/start → /place → /stop`
is wired up correctly.

### What we learned

* The dashboard-generated key was initially a *reservation* — the
  challenge API wasn't live yet, every auth endpoint 401'd. Getting a
  fresh key from the "Dexters_lab" account flipped that. If an auth key
  rejects everywhere but `/health` works, the key itself is the suspect.
* FastAPI error envelopes are never in the OpenAPI examples; always
  read the first error response before committing to a parser shape.

---

## Phase 2 — Local simulator (the load-bearing phase)

### What

* `src/geometry/orientations.py` — six canonical axis-aligned
  orientations, each a `(permutation, quaternion_wxyz)` pair.
* `src/sim/heightmap.py` — 2-D heightmap over the truck floor, 2 cm
  cells (100 × 130).
* `src/sim/density.py` — the exact API formula.
* `src/sim/stability.py` — a conservative COM-in-convex-hull-of-support
  check.
* `src/sim/simulator.py` — `SimState`, `apply_placement`, `run_episode`.
* `tests/test_sim_parity.py` — replays every dev-mode JSONL log and
  requires density within ±1 × 10⁻³ and per-box positions within ± 1 mm.

### Why

Every later phase uses sim density as a proxy for API density. If the
sim diverges, all those numbers are lies. So Phase 2's invariant is:
**for any dev-mode sequence, the sim produces the same final density
and the same per-box positions as the API**, within tolerance. Without
that, Phase 4 tuning, Phase 6 RL training, everything downstream is
chasing a ghost.

Second reason: speed. Running the heuristic against the API costs
~ 200 ms per placement (network). Running against the sim costs
~ 100 µs. For 25 compete games × 380 placements, that's ~ 30 minutes
real vs ~ 10 seconds simulated. Tuning loops of 30 – 100 iterations need
the fast path.

### How

#### Six orientations

A box has three body-frame dimensions `(d0, d1, d2)`. The 3! = 6
permutations of those three dims onto the world `x, y, z` axes are the
meaningful axis-aligned orientations. Adding 180° / 270° in-plane
rotations just gives mirror-image footprints — packing-equivalent for
rectangular boxes, so excluded.

Each orientation stores:
* `perm`: the tuple `(p0, p1, p2)` such that `world_dim[k] = body[perm[k]]`
* `quaternion`: a unit quaternion (wxyz) that realises that rotation

Quaternions are constructed by composing 90° rotations about x, y, z and
multiplying. Verified in a test: for each orientation, build `R` from
the quaternion and check `|R| · body = permuted_dims` — catches any
permutation/quaternion mismatch. Also verified the 6 perms cover all
permutations of {0, 1, 2}.

```
ORIENTATIONS:
  (0, 1, 2) : identity
  (1, 0, 2) : Rz(90°)
  (0, 2, 1) : Rx(-90°)
  (2, 0, 1) : Rz(90°) · Rx(-90°)
  (1, 2, 0) : Ry(-90°) · Rx(-90°)
  (2, 1, 0) : Ry(90°)
```

#### Heightmap — and the strict-inside cell fix

The grid stores top-of-stack `z` at each `(x, y)` cell. Default
resolution is 2 cm, giving `100 × 130` cells for the 2.0 × 2.6 m floor.
Cell math maps a real-world rectangle to a `[i0:i1) × [j0:j1)` slab.

The first cut used `int(round(x / res))` for all four bounds. That
broke parity on 2 out of 5 naive dev games. Diagnosis: the naive agent
placed two boxes touching at `y = 0.43 m`. Cell 21 spans `[0.42, 0.44)
m`, i.e. its centre is exactly at `0.43`. `0.43 / 0.02 = 21.5` in real
arithmetic, but in IEEE 754 it's `21.499999…`, which rounds *down* to
21. So box A (y ∈ [0, 0.43]) wrote cell 21, and box B (y ∈ [0.43, 0.752])
tried to read cell 21 as part of its footprint — and saw box A's height
sitting there. Phantom overlap.

Fix: lower bound uses `math.ceil((x - eps) / res)`, upper bound uses
`math.floor((x + eps) / res)`, with `eps = 1 × 10⁻⁹`. A cell is claimed
only if it lies *entirely* inside the box AABB. Adjacent boxes that
meet at a face claim disjoint cell sets — no phantom overlap. Cells
straddling a face belong to neither box, which discards a 2 cm-wide
strip per face (a sub-parity-tolerance discretisation loss; density
unaffected).

```python
# src/sim/heightmap.py
_CELL_EPS = 1e-9

def _cells(self, x0, y0, x1, y1):
    res, eps = self.resolution_m, self._CELL_EPS
    i0 = max(0, math.ceil((x0 - eps) / res))
    j0 = max(0, math.ceil((y0 - eps) / res))
    i1 = min(self.nx, math.floor((x1 + eps) / res))
    j1 = min(self.ny, math.floor((y1 + eps) / res))
    return i0, j0, i1, j1
```

After the fix: 10 dev-mode games (5 naive + 5 DBLF), all parity checks
pass. Density diff < 1 × 10⁻⁴ typically, always < 1 × 10⁻³. Positions
identical to API.

#### Stability — a conservative approximation

Compete mode runs real physics. We can't — and shouldn't, scope-wise —
wire up PyBullet. Instead: a placement is declared *stable* if the box's
centre of mass (its geometric centre, uniform density assumed) projects
inside the convex hull of its supporting cells (cells whose current
top-of-stack is within 1 cm of the box's proposed base z).

This is conservative in the sense that most real-physics-accepted
placements also pass this check, but some will be rejected. That's the
right direction for a safety filter: never claim stable when physics
would reject.

Convex hull is computed via an inline Andrew's monotone chain (≈ 50
LOC), so we avoid adding scipy as a dependency — especially relevant on
the Explorer cluster where conda environments can get fussy.

Dev mode skips physics entirely, so the parity test does not use the
stability check — `enforce_stability=True` is an opt-in flag for Phase 4+
compete-mode work.

#### Simulator

`SimState` holds: a `Heightmap`, a list of `PlacedBox`es, the running
`max_x_reached` float, the running `sum_volume` float, and a computed
`density` property. `apply_placement` is the single mutator: matches a
quaternion to one of the 6 orientations, checks truck bounds, checks
overlap via `top_in_rect`, optionally checks stability, then writes the
heightmap.

`run_episode` takes a box sequence and a policy callable. The policy
returns `(position, quaternion)` or `None` for `/stop`. That interface
is the same one every agent implements, which made Phase 1's naive
agent and Phase 3's DBLF agent pluggable into the same runner (both
against the API and against the sim) with zero glue code.

Benchmarked: 0.068 ms per placement attempt (500 random trials on an
empty grid). 150× under the 10 ms RL-step budget.

### What we learned

* Parity is the single most-valuable test. Every future "I wonder if
  this is right" moment has a definitive yes/no answer.
* Float-precision bugs at cell boundaries are subtle; the fix
  (strict-inside + explicit epsilon) is simple but has to be deliberate.
* Inline convex hull saves a transitive dependency that we'd otherwise
  be dragging through the entire project.

---

## Phase 3 — Extreme Points + DBLF

### What

* `src/geometry/extreme_points.py` — EP set maintenance + candidate
  generation.
* `src/heuristic/agent.py::ExtremePointsDBLFAgent` — EP candidates
  ranked by deepest-bottom-left-front tiebreak.
* `src/run/play_sim.py` — sim-only entrypoint for uniform-random
  synthetic runs.

### Why

Extreme Points is the standard starting point for 3D bin packing
because it cheaply restricts the candidate set to geometrically
meaningful anchors, instead of searching continuous `(x, y, z)`. The
reference is Crainic, Perboli, Tadei (2008). Our MVP uses the
simplified "3 forward corners per placement" variant; the paper's
full corner-projection refinement is a Phase-4 upgrade if it's needed.

DBLF as the tiebreak is a classical greedy that works well for
bottom-packed layouts: fill the floor before you stack, anchor new
boxes against the forward wall first.

### How

#### EP maintenance

Start with EP set = `{(0, 0, 0)}` (the truck's front-bottom-left
corner). After placing a box with AABB `(x0, y0, z0, x1, y1, z1)`:

1. Remove any EP strictly inside the new box's volume (`x0 < px < x1`
   on all axes; boundary EPs are kept).
2. Add the three forward corners: `(x1, y0, z0)`, `(x0, y1, z0)`,
   `(x0, y0, z1)`. Dedupe.

```python
def update_eps_for_new_box(eps, placed_aabb, tol=1e-9):
    x0, y0, z0, x1, y1, z1 = placed_aabb
    kept = [ep for ep in eps
            if not (x0+tol < ep[0] < x1-tol
                    and y0+tol < ep[1] < y1-tol
                    and z0+tol < ep[2] < z1-tol)]
    for new_ep in ((x1, y0, z0), (x0, y1, z0), (x0, y0, z1)):
        if new_ep not in kept:
            kept.append(new_ep)
    return kept
```

For stateless agents (like the one we use), `derive_eps_from_state`
rebuilds the EP set by replaying the placement history. Costs
`O(n_placements)` per call; `n ≤ 400`, no problem.

#### Candidate generation

For each EP and each of the 6 orientations, anchor the box's
lower-left-bottom corner to the EP. World dims = `orient.rotated_dims(body_dims)`.
Check truck fit; compute the actual base-z by "gravity snap"
(`max(ep.z, heightmap.top_in_rect(...))`), check the ceiling. Dedupe
by `(ep_x, ep_y, ep_z, wdx, wdy, wdz)` so cube-like boxes don't produce
six identical candidates.

```python
def generate_candidates(state, box_dimensions, eps=None):
    eps = eps or derive_eps_from_state(state)
    out, seen = [], set()
    for ex, ey, ez in eps:
        for orient in ORIENTATIONS:
            wdx, wdy, wdz = orient.rotated_dims(box_dimensions)
            key = (ex, ey, ez, wdx, wdy, wdz)
            if key in seen: continue
            seen.add(key)
            if ex + wdx > depth or ey + wdy > width: continue
            base_z = max(ez, hm.top_in_rect(ex, ey, ex+wdx, ey+wdy))
            if base_z + wdz > height: continue
            out.append(Candidate(ep=(ex,ey,ez), orientation=orient, ...))
    return out
```

Gravity snap is important: if the EP is at `z = 0.3` but the
heightmap under the footprint is only 0.1, the box falls to 0.1 —
not a "floating" placement the API would accept but that would
break subsequent EP reasoning.

#### DBLF tiebreak

```python
def _pick(candidates):
    return min(candidates,
               key=lambda c: (c.aabb[2], c.aabb[0], c.aabb[1]))
```

Lowest `z_base` first, then smallest `x`, then smallest `y`. That's
it. It's a one-liner because DBLF doesn't try to be smart — it
exploits the fact that the EP generator already restricted the search
to sensible anchors.

### What we measured

| population | mean density | notes |
|---|---|---|
| synthetic 20 games × 50 boxes, dims ~U[0.15, 0.7] | 25.7 % | synthetic is harder |
| dev-mode 6 games on live API (~915 boxes each) | **81.7 % ± 1.7 %** | gate was 35 – 45 % |

The plan expected 35 – 45 %; we sailed past it to 81.7 %. Not because
our EP implementation is magic — the API's distribution is simply
more packable than the synthetic uniform the plan anticipated. Of the
~ 915 boxes offered per game, total volume is 11.85 m³ on a 14.3 m³
truck (82.9 % theoretical max), box dims are mean 0.315 m ± 0.120 m
— lots of small-to-medium, very few awkward giants.

### What we learned

* When your baseline blows past its target, the distribution is more
  packable than the planner assumed. Good for us; invalidates the
  next-gate's target too (Phase 4).
* Simple algorithms with the right invariants (EP + gravity snap +
  DBLF) beat intricate ones without them.

---

## Phase 4 — Multi-criteria scorer, lookahead, tuner

### What

* `src/heuristic/scorer.py` — 8-feature evaluator + weighted sum.
* `src/heuristic/lookahead.py` — top-K, one-step lookahead with a
  `λ`-weighted next-box term.
* `src/heuristic/agent.py::MultiCriteriaAgent` — scorer + optional
  lookahead + density-drop `/stop` (disabled by default) +
  `support_threshold` safety filter + candidate cap.
* `scripts/tune_weights.py` — random search over the weight space,
  using real dev-mode log sequences as the training distribution.

### Why

Two jobs the scorer is supposed to do that DBLF can't:

1. **Safety filter** for compete mode. DBLF places at the lowest
   available `z` regardless of support quality; if that support is
   30 %, the physics engine will likely shift the box and the game
   terminates as `unstable`. The scorer's `support_threshold` drops
   cantilevers before they're sent.
2. **Richer tiebreak.** DBLF is lexicographic on `(z, x, y)`; it has no
   concept of "this placement flushes a wall" or "this placement creates
   an unreachable pocket." An 8-feature scorer can express those.

### Features

All features live on a [0, 1]-ish scale so weight magnitudes express
relative importance directly:

| feature | intuition | range |
|---|---|---|
| `surface_contact` | fraction of box's 5 non-top faces touching walls/floor/other boxes | [0, 1] |
| `wasted_volume` | unreachable gap volume under the box, normalised by truck volume | [0, ~0.1], **penalty** |
| `support` | fraction of base cells at z_base (contact with what's underneath) | [0, 1] |
| `height_variance` | signed: how much this placement raises (bad) or lowers (good) the heightmap top | [-1, 0] |
| `corner_bonus` | 1 if touching ≥ 2 walls / floor, else 0 | {0, 1} |
| `low_z_bonus` | `1 − z_base / truck_height` | [0, 1] |
| `front_anchor` | `1 − |x_base − current_min_x| / truck_depth` | [0, 1] |
| `next_box_fit` | 1 if the next box's smallest dim fits under the ceiling after this placement | {0, 1} |

`score(features, weights)` is a weighted sum; `wasted_volume` is the
lone penalty (the weight is positive in config; the scorer flips the
sign internally).

### Lookahead

For each of the top-K (default 5) scored candidates, fork the sim state
(heightmap copy + shallow list copy of placed_boxes), apply the
candidate, score the best next-box placement, and pick the candidate
with the highest `current_score + λ × best_next_score`. Fork cost is
~ 100 µs; top-K = 5 keeps the lookahead tractable.

### `/stop` safety net

Track running density per call. If density has dropped more than
`stop_peak_drop` below the running peak over the last `stop_window`
calls, return `None` (triggers `/stop`). We disabled this by default
after it fired on call 20 of a 915-box dev game (early-pack density
fluctuations are large; peak-drop-of-3 % doesn't mean anything
meaningful at that stage). Plan-suggested `0.03` is preserved as a
docstring suggestion with `stop_min_placements ≥ 200`.

### Candidate cap

Late-game, the EP set grows to 1000+ candidates. Feature compute is
~ 0.5 – 1 ms each; 1000 × lookahead(5) ≈ 5 s / decision — too slow.
`rank_candidates(..., max_candidates=64)` pre-filters by the DBLF cheap
sort before the expensive scoring. This cuts scorer wall time from
minutes-per-game to a second or two, at the (documented) cost of
confining the search to the neighbourhood DBLF already handles well.

### Tuner

`scripts/tune_weights.py` does random search (not Bayesian opt — the
surface is narrow and noisy; 30 – 100 random samples is the right
complexity). It uses box sequences extracted from real dev-mode JSONL
logs as the training distribution — much closer to the API's empirical
distribution than any synthetic uniform. Writes `configs/heuristic_tuned.yaml`
and `results/phase4_tune_best.json`.

### What we measured

| agent | dev-mode density (mean, 3 replayed dev-mode sequences) | wall time |
|---|---|---|
| DBLF                           | **82.3 %** | 14 s / game |
| scorer, default weights        | 23.6 %     | 1.4 s / game |
| scorer, tuned 30 iters         | 10.7 % *   | — |

\* tuning ran on sequences that were truncated to ≤ 200 boxes; DBLF
logs are ~ 380 boxes but mostly capture the first 250 boxes' dims (the
remaining are never seen by the agent that stopped the game). On these
truncated sequences, even DBLF only reaches ~ 30 %, so the tuning
number isn't directly comparable to the 82 % full-sequence DBLF.

### The honest assessment

The 8-feature additive scorer cannot replicate DBLF's lexicographic
`(z, x, y)` ordering without very aggressive weight magnitudes
(e.g. `low_z_bonus = 100`, `front_anchor = 10`, everything else near
zero). That's an architectural limitation: additive combinations of
bounded features are bounded, and no `ε`-scaled weight vector is going
to behave exactly like a hard lex order. A proper lex-in-features
construction is possible (e.g. `score = 1000·(1 − z/H) + 100·(1 − x/D)
+ (1 − y/W) + other`), but at that point the scorer is just DBLF with
a tiebreak over the other features — not a fundamentally richer model.

The scorer's likely real value shows up in compete mode, where the
`support_threshold` filter + explicit `wasted_volume` penalty should
reduce unstable terminations and pocket creation. We'll find out in
Phase 5.

Decision: **submit DBLF for Phase 5 compete**. Keep the scorer code
ready; if compete IQM < 50 %, revisit.

---

## Cross-phase design decisions

### Why Python (not C++ / Rust)

The sim benchmarks at 0.07 ms / placement attempt on pure Python +
numpy. The live API's `/place` round-trip is ~ 200 ms. For 50 games ×
400 placements, we're bounded by network, not by local compute. C++
buys us nothing in live mode; for RL training where we'd want
millions of sim steps, a 50× speedup from Cython or Rust would pay
off — but see "future work" below: it's not free to set up, and we
haven't shown we need it yet.

### Why 2 cm cells (not 1 cm or 1 mm)

1 mm cells would give 2000 × 2600 = 5.2 M cells, 40 MB per heightmap,
and 500× more work per `top_in_rect`. Gains are bounded by the parity
tolerance, which is already < 1 × 10⁻³ density difference; 2 cm
discretisation loss is smaller than that.

### Why no scipy, no networkx, no shapely

Each transitive dependency is a thing that can break on the Explorer
cluster's conda setup. Inline implementations (`convex_hull_2d`,
`point_in_convex_polygon`) are < 100 LOC combined and carry no
external risk.

### Why we log JSONL and keep `logs/` gitignored

Logs contain game IDs and the full placement history — valuable for
parity tests and replay, but not worth burning repo size or merge
noise on. The parity test auto-scans `logs/*_dev_*.jsonl`, so when a
new dev game is recorded, the test suite picks it up.

---

## What's next

* **Phase 5** — 25 compete games with DBLF, IQM gate ≥ 50 %.
  Results to `results/phase5_dblf_compete.json`. Pause to decide before
  spending more compete budget.
* **Phase 6** — Gymnasium env wrapping the sim. Observation: the
  heightmap, the current box dims, the next box dims, game progress.
  Action: `Discrete(K)` over the EP × orientation candidate set with
  action masking for invalid moves.
* **Phase 7** — PPO local sanity training (100k steps), 40 %+
  density gate on sim eval.
* **Phase 7.5** — Weights & Biases logging integrated into the
  trainer and eval loop.
* **Phase 8** — SLURM training on the Explorer cluster with
  `scripts/explorer_train.sbatch`, `environment.yml`, and
  `docs/explorer-training.md`.
* **Phase 9** — Plain RL vs hybrid-scorer compete evaluation; pick
  the best IQM.
* **Phase 10** — 50-game final submission, replay sanity-check,
  submission summary.
