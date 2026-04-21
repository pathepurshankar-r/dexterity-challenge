"""2-D heightmap simulator — stores top-of-stack z at each (x, y) grid cell.

The grid covers the truck floor: x ∈ [0, depth], y ∈ [0, width]. Default
resolution is 2 cm ⇒ 100 × 130 cells for the standard 2.0 × 2.6 m truck.
This is a coarse stand-in for full 3-D occupancy; it's fast to query and
sufficient for axis-aligned box packing.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

TRUCK_DEPTH = 2.0
TRUCK_WIDTH = 2.6
TRUCK_HEIGHT = 2.75
DEFAULT_RESOLUTION_M = 0.02
DEFAULT_SUPPORT_TOL_M = 0.01  # cells within 1 cm of z_base count as supporting


@dataclass
class Heightmap:
    depth_m: float = TRUCK_DEPTH
    width_m: float = TRUCK_WIDTH
    height_m: float = TRUCK_HEIGHT
    resolution_m: float = DEFAULT_RESOLUTION_M
    grid: np.ndarray = field(default=None)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.nx = int(round(self.depth_m / self.resolution_m))
        self.ny = int(round(self.width_m / self.resolution_m))
        if self.grid is None:
            self.grid = np.zeros((self.nx, self.ny), dtype=np.float64)

    # ---- cell math ----

    # Small numerical tolerance — cell boundaries are at integer multiples of
    # resolution_m but float math makes exact boundary values (e.g., 0.43 when
    # res=0.02) land as 21.499999… instead of 21.5. _CELL_EPS nudges ceil/floor
    # back to the intended integer without creating false cell overlap for
    # boxes that really do abut at an exact boundary.
    _CELL_EPS = 1e-9

    def _cells(
        self, x0: float, y0: float, x1: float, y1: float
    ) -> tuple[int, int, int, int]:
        """Return the half-open cell slab [i0, i1) × [j0, j1) containing the
        cells *strictly inside* the rectangle [x0, x1] × [y0, y1].

        Using ceil for the lower bound and floor for the upper bound means two
        boxes that touch at a face (e.g., box A ends at y=0.43 and box B starts
        at y=0.43) claim disjoint cell sets — no phantom-overlap detection on
        shared faces. Cells straddling the boundary are claimed by neither
        box, which introduces a (≤ 1 cell per face) discretisation error, but
        that's smaller than the parity tolerance and doesn't affect density.
        """
        res = self.resolution_m
        eps = self._CELL_EPS
        i0 = max(0, math.ceil((x0 - eps) / res))
        j0 = max(0, math.ceil((y0 - eps) / res))
        i1 = min(self.nx, math.floor((x1 + eps) / res))
        j1 = min(self.ny, math.floor((y1 + eps) / res))
        return i0, j0, i1, j1

    # ---- queries ----

    def top_in_rect(self, x0: float, y0: float, x1: float, y1: float) -> float:
        i0, j0, i1, j1 = self._cells(x0, y0, x1, y1)
        if i0 >= i1 or j0 >= j1:
            return 0.0
        return float(self.grid[i0:i1, j0:j1].max())

    def support_mask(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        z_base: float,
        tol_m: float = DEFAULT_SUPPORT_TOL_M,
    ) -> np.ndarray:
        """Boolean mask over the box's footprint cells; True where the current
        top-of-stack is within ``tol_m`` of ``z_base`` (i.e., the cell is
        actually in contact with the box's base)."""
        i0, j0, i1, j1 = self._cells(x0, y0, x1, y1)
        if i0 >= i1 or j0 >= j1:
            return np.zeros((0, 0), dtype=bool)
        sub = self.grid[i0:i1, j0:j1]
        return np.abs(sub - z_base) <= tol_m

    def support_fraction(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        z_base: float,
        tol_m: float = DEFAULT_SUPPORT_TOL_M,
    ) -> float:
        mask = self.support_mask(x0, y0, x1, y1, z_base, tol_m)
        if mask.size == 0:
            return 0.0
        return float(mask.sum()) / float(mask.size)

    # ---- mutation ----

    def place(self, x0: float, y0: float, x1: float, y1: float, z_top: float) -> None:
        i0, j0, i1, j1 = self._cells(x0, y0, x1, y1)
        if i0 >= i1 or j0 >= j1:
            return
        self.grid[i0:i1, j0:j1] = np.float64(z_top)

    # ---- utility ----

    def copy(self) -> "Heightmap":
        return Heightmap(
            depth_m=self.depth_m,
            width_m=self.width_m,
            height_m=self.height_m,
            resolution_m=self.resolution_m,
            grid=self.grid.copy(),
        )
