"""Unit tests for the evaluation runner — IQM maths + incremental-save + budget guard."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.api.client import RateLimited
from src.run.evaluate import (
    COMPETE_HARD_CAP,
    COMPETE_SOFT_CAP,
    _save_incremental,
    check_compete_budget,
    iqm,
)


def test_iqm_drops_quartile_from_each_end_for_25():
    values = list(range(25))  # 0..24
    # n=25, k=6, middle = values[6:19] = 6..18, mean = 12
    assert iqm(values) == 12.0


def test_iqm_on_small_sample_falls_back_to_mean():
    assert iqm([0.5, 0.6]) == 0.55


def test_iqm_empty():
    assert iqm([]) == 0.0


def test_iqm_is_robust_to_outliers():
    # Four low games, three mid, one high outlier — IQM trims outliers.
    vals = [0.1, 0.15, 0.2, 0.6, 0.62, 0.65, 0.68, 0.99]
    plain_mean = sum(vals) / len(vals)
    trimmed = iqm(vals)
    # IQM should be closer to the median than the outlier-pulled mean.
    assert trimmed > plain_mean


def test_save_incremental_is_atomic(tmp_path: Path):
    p = tmp_path / "out.json"
    _save_incremental(p, {"a": 1})
    assert json.loads(p.read_text()) == {"a": 1}
    _save_incremental(p, {"a": 2})
    assert json.loads(p.read_text()) == {"a": 2}


class _FakeClient:
    def __init__(self, games_today: int):
        self._games_today = games_today

    def my_games(self) -> dict:
        return {"summary": {"games_today": self._games_today, "daily_limit": COMPETE_HARD_CAP}}


def test_budget_guard_passes_with_headroom():
    # 40 used, asking for 5 more — within soft cap 45 and hard cap 50.
    check_compete_budget(_FakeClient(40), n_games=5)  # should not raise


def test_budget_guard_blocks_at_soft_cap():
    # 45 used, soft cap reached — refuse before starting.
    with pytest.raises(RateLimited) as ei:
        check_compete_budget(_FakeClient(COMPETE_SOFT_CAP), n_games=1)
    assert ei.value.code == "compete_soft_cap"


def test_budget_guard_blocks_when_requested_games_exceed_hard_cap():
    # 40 used, asking for 15 more → would hit 55, over the 50 hard cap.
    with pytest.raises(RateLimited) as ei:
        check_compete_budget(_FakeClient(40), n_games=15)
    assert ei.value.code == "compete_hard_cap"


def test_budget_guard_soft_cap_is_strict():
    """Soft cap 45 is a hard stop — no new runs when games_today >= 45, even
    if hard cap would still have headroom."""
    # 44 used + 1 requested = 45 — still under soft cap, allowed.
    check_compete_budget(_FakeClient(44), n_games=1)
    # 45 used — soft cap reached, refuse even if user asked for 1.
    with pytest.raises(RateLimited) as ei:
        check_compete_budget(_FakeClient(45), n_games=1)
    assert ei.value.code == "compete_soft_cap"


def test_budget_guard_allows_n_games_up_to_headroom():
    # 30 used + 15 requested = 45 — within soft cap, allowed.
    check_compete_budget(_FakeClient(30), n_games=15)
    # 30 used + 21 requested = 51 — exceeds hard cap 50, blocked.
    with pytest.raises(RateLimited):
        check_compete_budget(_FakeClient(30), n_games=21)
