"""Phase-2 parity gate: replay every recorded dev-mode game through the local
simulator and require the final density to match the API's within ±0.001.

The test scans ``logs/*_dev_*.jsonl`` for games captured by GameLogger. It is
skipped automatically when no such logs exist. The intended workflow is:

    # generate a handful of dev-mode games (free / unlimited)
    uv run python -m src.run.play_heuristic --mode dev   # × 5
    uv run pytest tests/test_sim_parity.py -v

Failure here means the sim and the dev-mode API disagree, which is the
load-bearing invariant for every later phase. Do not tune past it.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.sim.simulator import SimState, apply_placement

LOGS_DIR = Path("logs")
PARITY_TOLERANCE_DENSITY = 1e-3
PARITY_TOLERANCE_POSITION_M = 1e-3


def _dev_mode_logs() -> list[Path]:
    if not LOGS_DIR.exists():
        return []
    return sorted(LOGS_DIR.glob("*_dev_*.jsonl"))


def _replay(events: list[dict]) -> tuple[SimState, float]:
    """Replay place_request events onto a fresh sim. Returns (state, final_api_density)."""
    state = SimState()
    api_density = 0.0
    # We need the dimensions from each box — those come from start.current_box /
    # place_response.current_box. Track the latest current_box seen.
    latest_box_by_id: dict[str, dict] = {}
    for ev in events:
        kind = ev.get("kind")
        payload = ev.get("payload", {})
        if kind == "start":
            cb = payload.get("current_box") or {}
            if cb.get("id"):
                latest_box_by_id[cb["id"]] = cb
        elif kind == "place_response":
            api_density = float(payload.get("density") or 0.0)
            cb = payload.get("current_box") or {}
            if isinstance(cb, dict) and cb.get("id"):
                latest_box_by_id[cb["id"]] = cb
        elif kind == "place_request":
            box_id = payload["box_id"]
            box = latest_box_by_id.get(box_id)
            if box is None:
                pytest.fail(f"place_request for unknown box {box_id}")
            apply_placement(
                state,
                box_id,
                box["dimensions"],
                payload["position"],
                payload["orientation_wxyz"],
            )
    return state, api_density


@pytest.mark.parametrize("log_path", _dev_mode_logs(), ids=lambda p: p.name)
def test_sim_matches_dev_mode(log_path: Path):
    events = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
    state, api_density = _replay(events)
    assert abs(state.density - api_density) <= PARITY_TOLERANCE_DENSITY, (
        f"{log_path.name}: sim density={state.density:.6f} vs api={api_density:.6f} "
        f"(diff {abs(state.density - api_density):.6f})"
    )


def test_parity_logs_exist_warning():
    """Fails loudly only when we explicitly ask for parity but have no logs.
    This is a no-op when logs are present; when absent it skips with guidance.
    """
    if not _dev_mode_logs():
        pytest.skip(
            "No dev-mode logs in logs/ — run `uv run python -m src.run.play_heuristic "
            "--mode dev` a few times to generate parity data (needs a working API key)."
        )
