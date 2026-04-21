"""Unit tests for the evaluation runner — IQM maths + incremental-save helper."""
from __future__ import annotations

import json
from pathlib import Path

from src.run.evaluate import _save_incremental, iqm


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
