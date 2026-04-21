"""Unit tests for the 6 canonical axis-aligned orientations."""
from __future__ import annotations

import numpy as np

from src.geometry.orientations import ORIENTATIONS, quat_to_matrix


def test_six_orientations_present():
    assert len(ORIENTATIONS) == 6


def test_perms_cover_all_permutations_of_three():
    perms = {o.perm for o in ORIENTATIONS}
    expected = {
        (0, 1, 2),
        (1, 0, 2),
        (0, 2, 1),
        (2, 0, 1),
        (1, 2, 0),
        (2, 1, 0),
    }
    assert perms == expected


def test_names_unique():
    names = {o.name for o in ORIENTATIONS}
    assert len(names) == 6


def test_quaternions_normalised():
    for o in ORIENTATIONS:
        n = float(np.linalg.norm(o.quaternion))
        assert abs(n - 1.0) < 1e-9, f"{o.name}: norm={n}"


def test_quaternion_matches_perm_via_rotation_matrix():
    """For each orientation, building the rotation matrix from the quaternion
    and computing AABB extents of a unit cube scaled by body dims must yield
    dimensions permuted according to ``perm``.
    """
    body_dims = np.array([2.0, 3.0, 5.0])  # distinct so permutations are detectable
    for o in ORIENTATIONS:
        R = quat_to_matrix(o.quaternion)
        # world_dim[k] = sum_i |R[k, i]| * body[i]. Axis-aligned rotations have exactly
        # one non-zero entry per row/column with |value| = 1.
        world_dims = np.abs(R) @ body_dims
        expected = np.array(
            [body_dims[o.perm[0]], body_dims[o.perm[1]], body_dims[o.perm[2]]]
        )
        assert np.allclose(world_dims, expected, atol=1e-6), (
            f"{o.name}: R·body ≠ perm. R=\n{R}\nexpected {expected}, got {world_dims}"
        )


def test_rotated_dims_helper_matches_perm():
    body = (2.0, 3.0, 5.0)
    for o in ORIENTATIONS:
        rd = o.rotated_dims(body)
        assert rd == (body[o.perm[0]], body[o.perm[1]], body[o.perm[2]])


def test_identity_orientation_is_first():
    o = ORIENTATIONS[0]
    assert o.perm == (0, 1, 2)
    assert o.quaternion == (1.0, 0.0, 0.0, 0.0)
