"""Phase-1 naive row-by-row floor agent. Kept as a regression baseline and the
API plumbing smoke target.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.sim.heightmap import TRUCK_DEPTH, TRUCK_WIDTH

IDENTITY_QUAT: list[float] = [1.0, 0.0, 0.0, 0.0]


def naive_floor_position(
    dims: list[float] | tuple[float, float, float],
    cursor: tuple[float, float, float],
) -> tuple[list[float] | None, tuple[float, float, float]]:
    """Return (centre_position, new_cursor) or (None, cursor) if the box won't fit."""
    length, width, height = dims
    x, y, row_max_length = cursor
    if y + width > TRUCK_WIDTH + 1e-9:
        x += row_max_length
        y = 0.0
        row_max_length = 0.0
    if x + length > TRUCK_DEPTH + 1e-9:
        return None, cursor
    centre = [x + length / 2.0, y + width / 2.0, height / 2.0]
    new_cursor = (x, y + width, max(row_max_length, length))
    return centre, new_cursor


@dataclass
class NaiveFloorAgent:
    """Places every box flat on the floor, left-to-right, wrapping rows as
    needed. No rotation. Returns ``None`` when depth budget runs out.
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
        cursor = (self.cursor_x, self.cursor_y, self.row_max_length)
        centre, new_cursor = naive_floor_position(current_box["dimensions"], cursor)
        if centre is None:
            return None
        self.cursor_x, self.cursor_y, self.row_max_length = new_cursor
        return centre, IDENTITY_QUAT
