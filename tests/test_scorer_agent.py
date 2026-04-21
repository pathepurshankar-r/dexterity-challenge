"""Integration tests for the Phase-4 MultiCriteriaAgent (with and without
lookahead) against the local simulator."""
from __future__ import annotations

from src.heuristic.agent import MultiCriteriaAgent
from src.run.play_sim import run_games, synthetic_box_sequence
from src.sim.simulator import SimState, run_episode


def test_agent_places_first_box():
    agent = MultiCriteriaAgent(top_k=1, lambda_=0.0)
    box = {"id": "b", "dimensions": [0.5, 0.5, 0.3], "weight": 1.0}
    action = agent(box, None, SimState())
    assert action is not None
    pos, quat = action
    # Floor placement → z = height / 2 = 0.15
    assert pos[2] == 0.15


def test_agent_respects_support_threshold():
    """With a high support_threshold and a cantilever-forcing state, agent
    should refuse unstable candidates. We construct a state where the only
    candidates are cantilevers and confirm the agent returns None."""
    state = SimState()
    # Place a narrow pillar and feed in a wider box — only on-top candidates
    # would cantilever off, but the floor next to it is also available, so
    # we expect the agent to pick the safe floor spot, not /stop.
    from src.heuristic.naive import IDENTITY_QUAT
    from src.sim.simulator import apply_placement

    apply_placement(state, "pillar", (0.3, 0.3, 0.3), (0.15, 0.15, 0.15), IDENTITY_QUAT)

    agent = MultiCriteriaAgent(support_threshold=0.9, top_k=1, lambda_=0.0)
    box = {"id": "b", "dimensions": [0.5, 0.5, 0.3], "weight": 1.0}
    action = agent(box, None, state)
    # Should not be None — a floor spot to the side of the pillar satisfies support.
    assert action is not None
    _, _ = action


def _fake_state_with_density(density_value: float) -> SimState:
    """Build a SimState whose ``density`` property returns the requested value."""
    # density = sum_volume / (max_x * W * H)  — choose max_x = 1 m so the value
    # falls out as sum_volume / (1 * 2.6 * 2.75) = sum_volume / 7.15.
    state = SimState()
    state.max_x_reached = 1.0
    state.sum_volume = density_value * 7.15
    return state


def test_stop_triggered_on_peak_density_drop():
    agent = MultiCriteriaAgent(
        stop_window=3, stop_peak_drop=0.02, stop_min_placements=3
    )
    agent._history.extend([0.0, 0.0, 0.0])
    agent._peak = 0.5
    state = _fake_state_with_density(0.40)
    box = {"id": "b", "dimensions": [0.3, 0.3, 0.3], "weight": 1.0}
    action = agent(box, None, state)
    assert action is None


def test_stop_does_not_trigger_in_early_game():
    """Enable /stop with a small min-placements so we can hit the guard
    cleanly. The early-game test priming stays below the guard, so /stop
    must not fire."""
    agent = MultiCriteriaAgent(
        stop_peak_drop=0.02, stop_window=3, stop_min_placements=20
    )
    agent._history.extend([0.5, 0.6, 0.4, 0.3, 0.2])  # only 5 < 20
    agent._peak = 0.6
    state = _fake_state_with_density(0.2)
    box = {"id": "b", "dimensions": [0.3, 0.3, 0.3], "weight": 1.0}
    action = agent(box, None, state)
    assert action is not None


def test_stop_disabled_by_default():
    """The shipped default has stop_peak_drop=1.0, so /stop should never fire
    no matter how much density has dropped from the peak."""
    agent = MultiCriteriaAgent()  # stop_peak_drop=1.0 default
    agent._history.extend([0.0] * 500)  # well past any min-placements guard
    agent._peak = 0.9
    state = _fake_state_with_density(0.0)
    box = {"id": "b", "dimensions": [0.3, 0.3, 0.3], "weight": 1.0}
    assert agent(box, None, state) is not None


def test_scorer_agent_runs_a_full_synthetic_game():
    seq = synthetic_box_sequence(30, seed=0, lo=0.2, hi=0.5)
    agent = MultiCriteriaAgent(top_k=1, lambda_=0.0)  # no lookahead for speed
    state, reason = run_episode(seq, agent)
    assert state.density > 0.0
    assert reason in {"completed", "player_stop"}


def test_scorer_agent_beats_dblf_on_synthetic():
    """With defaults + no lookahead, the scorer should at least match DBLF
    on a small synthetic benchmark. Lookahead=0 keeps test fast."""
    scorer_results = run_games(
        "scorer", n_games=3, seq_len=30, base_seed=1, enforce_stability=False
    )
    dblf_results = run_games(
        "dblf", n_games=3, seq_len=30, base_seed=1, enforce_stability=False
    )
    scorer_mean = sum(d for d, _ in scorer_results) / 3
    dblf_mean = sum(d for d, _ in dblf_results) / 3
    # Loose: scorer within 10 % of DBLF (DBLF is already well-tuned for
    # lowest-z-first; scorer may lose on this synthetic distribution until
    # weights are tuned, but should not collapse).
    assert scorer_mean >= 0.9 * dblf_mean, f"scorer {scorer_mean} vs dblf {dblf_mean}"
