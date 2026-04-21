"""Six axis-aligned box orientations (3 up-axes × 2 in-plane rotations).

Each orientation is a ``(permutation, quaternion_wxyz, name)`` triple. The
permutation describes how body-frame dim indices map onto world axes:
``world_dim[k] = body_dims[perm[k]]``. The quaternion is what we send to the
API; quaternions are in wxyz order and unit-norm.

The 6 permutations cover all 3! permutations of the body dims. In-plane
180°/270° rotations are excluded — they produce mirror-image footprints that
are packing-equivalent to the 0°/90° choices for rectangular boxes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

Quaternion = tuple[float, float, float, float]  # (w, x, y, z)
Permutation = tuple[int, int, int]  # world[k] = body[perm[k]]


@dataclass(frozen=True)
class Orientation:
    perm: Permutation
    quaternion: Quaternion
    name: str

    def rotated_dims(
        self, body_dims: tuple[float, float, float] | list[float]
    ) -> tuple[float, float, float]:
        return (
            float(body_dims[self.perm[0]]),
            float(body_dims[self.perm[1]]),
            float(body_dims[self.perm[2]]),
        )


def _quat_axis_angle(axis: tuple[float, float, float], angle: float) -> Quaternion:
    c = math.cos(angle / 2)
    s = math.sin(angle / 2)
    return (c, axis[0] * s, axis[1] * s, axis[2] * s)


def _quat_mul(a: Quaternion, b: Quaternion) -> Quaternion:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


_I: Quaternion = (1.0, 0.0, 0.0, 0.0)
_Rz90 = _quat_axis_angle((0.0, 0.0, 1.0), math.pi / 2)
_RxNeg90 = _quat_axis_angle((1.0, 0.0, 0.0), -math.pi / 2)
_Ry90 = _quat_axis_angle((0.0, 1.0, 0.0), math.pi / 2)
_RyNeg90 = _quat_axis_angle((0.0, 1.0, 0.0), -math.pi / 2)


ORIENTATIONS: tuple[Orientation, ...] = (
    Orientation((0, 1, 2), _I, "up_z_id"),
    Orientation((1, 0, 2), _Rz90, "up_z_90"),
    Orientation((0, 2, 1), _RxNeg90, "up_y_id"),
    Orientation((2, 0, 1), _quat_mul(_Rz90, _RxNeg90), "up_y_90"),
    Orientation((1, 2, 0), _quat_mul(_RyNeg90, _RxNeg90), "up_x_id"),
    Orientation((2, 1, 0), _Ry90, "up_x_90"),
)


def quat_to_matrix(q: Quaternion):
    """Convert a wxyz quaternion to a 3×3 rotation matrix (numpy ndarray)."""
    import numpy as np

    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
            [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
            [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
        ],
        dtype=float,
    )
