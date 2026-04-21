"""Phase-1 naive row-by-row floor agent. Kept so the API plumbing can be
smoke-tested once the live challenge opens, and as a regression baseline.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.sim.heightmap import TRUCK_DEPTH, TRUCK_WIDTH

IDENTITY_QUAT: list[float] = [1.0, 0.0, 0.0, 0.0]


@dataclass
class NaiveFloorAgent:
    """Places every box flat on the floor, left-to-right, wrapping to a new
    row when the truck width is exhausted. No rotation. Returns ``None`` when
    the depth budget runs out.
    """

    cursor_x: float = 0.0
    cursor_y: float = 0.0
    row_max_length: float = 0.0

    def reset(self) -> None:
        self.cursor_x = 0.0
        self.cursor_y = 0.0
        self.row_max_length = 0.0

    def __call__(
        self, current_box: dict[str, Any], next_box: dict[str, Any] | None, state: Any
    ) -> tuple[list[float], list[float]] | None:
        length, width, height = current_box["dimensions"]
        x, y, rmax = self.cursor_x, self.cursor_y, self.row_max_length
        if y + width > TRUCK_WIDTH + 1e-9:
            x += rmax
            y = 0.0
            rmax = 0.0
        if x + length > TRUCK_DEPTH + 1e-9:
            return None
        centre = [x + length / 2.0, y + width / 2.0, height / 2.0]
        self.cursor_x = x
        self.cursor_y = y + width
        self.row_max_length = max(rmax, length)
        return centre, IDENTITY_QUAT
