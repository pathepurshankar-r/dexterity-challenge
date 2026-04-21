"""Unit tests for the JSONL game logger."""
from __future__ import annotations

import json
from pathlib import Path

from src.api.logging import GameLogger


def test_logger_creates_file_and_appends_events(tmp_path: Path):
    with GameLogger.create(mode="dev", game_id="gX", root=tmp_path) as log:
        log.event("start", {"boxes_remaining": 10})
        log.event("place_request", {"box_id": "b1", "position": [0, 0, 0]})

    files = list(tmp_path.glob("*_dev_gX.jsonl"))
    assert len(files) == 1
    lines = files[0].read_text().strip().splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["kind"] == "start"
    assert first["payload"]["boxes_remaining"] == 10
    assert "ts" in first


def test_logger_sanitizes_game_id(tmp_path: Path):
    with GameLogger.create(mode="compete", game_id="a/b", root=tmp_path) as log:
        log.event("noop")
    files = list(tmp_path.glob("*_compete_a_b.jsonl"))
    assert len(files) == 1


def test_logger_close_makes_event_raise(tmp_path: Path):
    log = GameLogger.create(mode="dev", game_id="g1", root=tmp_path)
    log.close()
    import pytest

    with pytest.raises(RuntimeError):
        log.event("x")
