"""Density formula — matches the challenge API exactly.

density = sum(box_volume) / (max_x_reached × truck_width × truck_height)

The denominator uses ``max_x_reached`` (not the full truck depth), which is
what penalises scattered placements: reaching far forward blows up the
denominator even if the interior is mostly empty.
"""
from __future__ import annotations


def density(
    sum_box_volume: float,
    max_x_reached: float,
    truck_width: float,
    truck_height: float,
) -> float:
    if max_x_reached <= 0.0 or sum_box_volume <= 0.0:
        return 0.0
    return sum_box_volume / (max_x_reached * truck_width * truck_height)
