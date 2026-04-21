"""JSONL game logger — one file per game, one event per line.

Every run-script should open a ``GameLogger`` for each game and emit events for
start / place_request / place_response / stop / stop_response. Files live under
``logs/<utc_timestamp>_<mode>_<game_id>.jsonl`` (the ``logs/`` directory is
gitignored). This is the primary debug surface for post-hoc failure analysis.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO


@dataclass
class GameLogger:
    path: Path
    _fh: TextIO | None = field(default=None, repr=False)

    @classmethod
    def create(cls, mode: str, game_id: str, root: Path | str = "logs") -> "GameLogger":
        root_path = Path(root)
        root_path.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        safe_gid = str(game_id).replace("/", "_")
        path = root_path / f"{ts}_{mode}_{safe_gid}.jsonl"
        inst = cls(path=path)
        inst._fh = path.open("a", encoding="utf-8")
        return inst

    def event(self, kind: str, payload: dict[str, Any] | None = None) -> None:
        if self._fh is None:
            raise RuntimeError("logger not opened (use GameLogger.create)")
        line = json.dumps(
            {"ts": time.time(), "kind": kind, "payload": payload or {}},
            default=str,
        )
        self._fh.write(line + "\n")
        self._fh.flush()

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> "GameLogger":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
