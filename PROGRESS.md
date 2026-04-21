# PROGRESS — Solution B Execution Log

Single source of truth for Solution B (GOPT-based RL) autonomous
execution. Updated **before** each commit by Claude Code. Human reads
this top-to-bottom to understand current state.

Canonical plan: [`docs/solution-b-plan.md`](docs/solution-b-plan.md).
Deep review with fix rationale: [`docs/solution-b-plan-review.md`](docs/solution-b-plan-review.md).

---

## Baseline (before Phase 6)

| Metric | Value |
|---|---|
| Branch | `main`, clean tree |
| Tests passing | 139 / 139 |
| Sim-parity tests | 16 / 16 (dev-mode density within ±1e-3, positions ±1 mm) |
| DBLF dev-mode density | 0.817 mean over 6 games |
| DBLF compete IQM | 0.130 (8-game Phase 5 batch) |
| Server-side IQM (all 32 compete on record) | 0.061 (dragged by 15 pre-fix disasters) |
| Leaderboard display name | Rahul Sha (32 compete games on record, eligible) |
| Compete budget today | 47 / 50 used, 3 remaining |

## Phase 6a — Vendor GOPT (PENDING)

| Field | Value |
|---|---|
| Status | 🔲 not started |
| Branch | `feature/GOPT` (to be created) |
| Time budget | 8 h (hard stop 12 h) |
| Gate | 10 k – 40 k step GOPT smoke run shows loss trending down |
| Pivot | if fails: `feature/sb3-fallback` off main |

---

## Phase 6b — Scrape empirical box distribution (PENDING)
| Field | Value |
|---|---|
| Status | 🔲 not started |
| Gate | ≥ 20 000 unique boxes, KL vs Phase 5 dist < 0.1 |
| Time budget | 6 h |

## Phase 6c — Adapter skeleton, 2-ori sidestep (PENDING)
| Field | Value |
|---|---|
| Status | 🔲 not started |
| Gate | 100 random-policy episodes, mean density ≥ 0.10 |
| Time budget | 8 h |

## Phase 6d — Reward A/B harness (PENDING)
| Field | Value |
|---|---|
| Status | 🔲 not started |
| Gate | reward tests pass, both formulations selectable |
| Time budget | 3 h |

## Phase 6e — Strict stability + measured stochastic settle (PENDING)
| Field | Value |
|---|---|
| Status | 🔲 not started |
| Gate | strict check rejects ≥ 80 % of pre-cascade Phase 5 placements |
| Time budget | 5 h |

## Phase 6f — 6-orientation model surgery (PENDING)
| Field | Value |
|---|---|
| Status | 🔲 not started |
| Gate | property test + random-policy smoke with 6-ori ≥ 2-ori baseline |
| Time budget | 12 h |

## Phase 6g — BC warm-start (PENDING)
| Field | Value |
|---|---|
| Status | 🔲 not started |
| Gate | BC policy ≥ 0.40 mean density; skip_rate < 0.20; pairs ≥ 8000 |
| Time budget | 4 h |

## Phase 7 — Local 500 k PPO (PENDING)
| Field | Value |
|---|---|
| Status | 🔲 not started |
| Gate | density ≥ BC + 0.05; unstable_rate down ≥ 30 %; KL < 0.05 |
| Time budget | 8 h |

## Phase 8 — Cluster 40 M + fine-tune (PENDING, requires human)
| Field | Value |
|---|---|
| Status | 🔲 not started |
| Gate | best checkpoint ≥ 0.55 mean density on 100 sim episodes |
| Human action | submit sbatch via `CLUSTER_ACTION_REQUIRED.md` |

## Phase 9a — RL-only compete eval (PENDING, uses compete budget)
## Phase 9b — Hybrid α-mix (PENDING, uses compete budget)
## Phase 9c — Submission agent selection (PENDING)
## Phase 10 — Final 50-game submission (PENDING)

---

## Changelog

- 2026-04-21 (initial): PROGRESS.md scaffolded from canonical plan.
