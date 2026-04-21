"""Tests for EmpiricalBoxSampler (Phase 6b → 6c handoff)."""
from __future__ import annotations

import json

import pytest

from src.rl.gopt_adapter.box_sampler import EmpiricalBoxSampler


def test_from_jsonl_loads_boxes(tmp_path):
    p = tmp_path / "boxes.jsonl"
    p.write_text(
        json.dumps({"id": "a", "dimensions": [0.2, 0.3, 0.4], "weight": 1.0}) + "\n"
        + json.dumps({"id": "b", "dimensions": [0.1, 0.5, 0.2], "weight": 2.0}) + "\n"
    )
    s = EmpiricalBoxSampler.from_jsonl(p)
    assert len(s) == 2


def test_from_jsonl_raises_on_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        EmpiricalBoxSampler.from_jsonl(tmp_path / "nope.jsonl")


def test_fallback_uniform_works_without_data():
    s = EmpiricalBoxSampler.fallback_uniform(n=100)
    assert len(s) == 100
    seq = s.sample_sequence(50, seed=42)
    assert len(seq) == 50
    # each entry has the right shape
    for item in seq:
        assert set(item.keys()) >= {"id", "dimensions", "weight"}
        assert len(item["dimensions"]) == 3
        for d in item["dimensions"]:
            assert 0.12 <= d <= 0.60


def test_sequence_is_deterministic_for_fixed_seed():
    s = EmpiricalBoxSampler.fallback_uniform(n=200, seed=1)
    a = s.sample_sequence(30, seed=7)
    b = s.sample_sequence(30, seed=7)
    assert [x["dimensions"] for x in a] == [x["dimensions"] for x in b]


def test_empty_boxes_list_raises():
    with pytest.raises(ValueError):
        EmpiricalBoxSampler([])


def test_distribution_stats_roughly_match_source():
    import statistics
    boxes = [{"id": f"x{i}", "dimensions": [0.3, 0.3, 0.3], "weight": 1.0} for i in range(100)]
    s = EmpiricalBoxSampler(boxes)
    seq = s.sample_sequence(500, seed=5)
    all_d = [d for item in seq for d in item["dimensions"]]
    assert statistics.mean(all_d) == pytest.approx(0.3, abs=1e-9)
