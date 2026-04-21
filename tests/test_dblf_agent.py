"""Unit tests for the Extreme-Points + DBLF baseline agent."""
from __future__ import annotations

from src.heuristic.agent import ExtremePointsDBLFAgent
from src.heuristic.naive import IDENTITY_QUAT
from src.run.play_sim import run_games, synthetic_box_sequence
from src.sim.simulator import SimState, apply_placement, run_episode


def test_agent_places_first_box_at_origin():
    agent = ExtremePointsDBLFAgent()
    box = {"id": "b1", "dimensions": [0.4, 0.6, 0.5], "weight": 1.0}
    pos, quat = agent(box, None, SimState())
    # Body dims (0.4, 0.6, 0.5); six orientations give three distinct world-x
    # extents: 0.4, 0.5, 0.6. Front-anchored DBLF picks smallest x1 ⇒ world
    # x-extent 0.4 ⇒ centre x = 0.2. Ties broken by smallest y. The short-x
    # identity orientation happens to match, but the tiebreak is what picks it.
    assert pos[0] == 0.2


def test_agent_prefers_smallest_x_right_face_over_smallest_x_base():
    """Two candidates on the floor at the same EP (x0=0, y0=0): one with
    world dims (0.4, 0.6, 0.5) → x1=0.4, another with (0.6, 0.4, 0.5) → x1=0.6.
    Front-anchored tiebreak picks the smaller x1 to minimise max_x_reached."""
    agent = ExtremePointsDBLFAgent()
    # Body dims (0.4, 0.6, 0.5) — distinct, so both orientations exist
    box = {"id": "b1", "dimensions": [0.4, 0.6, 0.5], "weight": 1.0}
    pos, _ = agent(box, None, SimState())
    # Winner is x1 = 0.4 ⇒ centre x = 0.2 (not 0.3, which would be x1 = 0.6)
    assert pos[0] == 0.2


def test_agent_prefers_lowest_z():
    """After placing a box on the floor, the next box should also go on the
    floor next to it, not stacked (DBLF prefers lowest z)."""
    state = SimState()
    apply_placement(state, "a", (0.5, 0.5, 0.5), (0.25, 0.25, 0.25), list(IDENTITY_QUAT))

    agent = ExtremePointsDBLFAgent()
    box = {"id": "b", "dimensions": [0.4, 0.4, 0.4], "weight": 1.0}
    pos, _ = agent(box, None, state)
    # Base z should be 0 (floor), not 0.5 (on top of a)
    assert pos[2] == 0.2  # half the box's height — floor anchored


def test_agent_returns_none_when_nothing_fits():
    state = SimState()
    agent = ExtremePointsDBLFAgent()
    box = {"id": "b", "dimensions": [3.0, 3.0, 3.0], "weight": 1.0}  # bigger than truck
    assert agent(box, None, state) is None


def test_agent_completes_small_sequence():
    seq = synthetic_box_sequence(8, seed=0, lo=0.2, hi=0.4)
    agent = ExtremePointsDBLFAgent()
    state, reason = run_episode(seq, agent)
    assert reason == "completed"
    assert state.density > 0.0


def test_dblf_on_synthetic_runs_to_completion():
    """Smoke-level: the agent shouldn't crash across 5 short sequences and
    should produce non-trivial density. NOT a density gate — that requires
    the real API distribution (pending launch)."""
    results = run_games("dblf", n_games=5, seq_len=30, base_seed=1)
    densities = [d for d, _ in results]
    assert all(d > 0.0 for d in densities)
    # Loose bound: at minimum, DBLF should be well above the naive-floor agent
    assert sum(densities) / len(densities) > 0.15


def test_dblf_beats_naive_on_synthetic():
    dblf_mean = sum(d for d, _ in run_games("dblf", 5, 30, base_seed=2)) / 5
    naive_mean = sum(d for d, _ in run_games("naive", 5, 30, base_seed=2)) / 5
    assert dblf_mean > naive_mean, f"DBLF ({dblf_mean:.3f}) should beat naive ({naive_mean:.3f})"
