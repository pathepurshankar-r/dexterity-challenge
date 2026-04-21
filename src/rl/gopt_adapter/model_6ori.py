"""Phase 6f — GOPT model fork with 6-orientation action space.

Forks three pieces of ``vendor/GOPT/model.py`` that hard-code ``2`` for
orientations:

1. ``ActorHead6Ori`` — replaces the ``mask.reshape(batch, -1, 2)`` in
   the padding-mask path with ``...reshape(batch, -1, 6)``.
2. ``CriticHead6Ori`` — same mask reshape.
3. ``obs2input_6ori`` — reshapes ``next_size`` from ``(batch, 18)`` to
   ``(batch, 6, 3)`` instead of ``(batch, 6)`` → ``(batch, 2, 3)``.

The ``ShareNet`` encoder is dimension-agnostic so it's reused as-is.
Logits shape becomes ``(batch, k_placement * 6)`` — flat index
``ems_idx * 6 + ori_idx``.

Upstream vendored code is not modified — this fork lives in our namespace
so ``git subtree pull vendor/GOPT`` stays clean.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

# Make vendored GOPT importable when using its PPO/Trainer in Phase 7.
_GOPT_PATH = Path(__file__).resolve().parents[3] / "vendor" / "GOPT"
if str(_GOPT_PATH) not in sys.path:
    sys.path.insert(0, str(_GOPT_PATH))

import torch
import torch.nn as nn

# Upstream building blocks we reuse unchanged.
import model as _gopt_model  # vendor/GOPT/model.py

N_ORIENTATIONS = 6


def translate_action(action_idx: int, n_placements: int) -> Tuple[int, int]:
    """Flat action index → (ems_idx, ori_idx). Inverse of
    ``ems_idx * N_ORIENTATIONS + ori_idx``."""
    if not (0 <= action_idx < n_placements * N_ORIENTATIONS):
        raise ValueError(
            f"action {action_idx} out of range [0, {n_placements * N_ORIENTATIONS})"
        )
    ems_idx, ori_idx = divmod(action_idx, N_ORIENTATIONS)
    return ems_idx, ori_idx


def pack_action(ems_idx: int, ori_idx: int) -> int:
    if not (0 <= ori_idx < N_ORIENTATIONS):
        raise ValueError(f"ori_idx {ori_idx} out of range")
    return ems_idx * N_ORIENTATIONS + ori_idx


class ActorHead6Ori(_gopt_model.ActorHead):
    """Upstream ActorHead with the mask reshape widened from 2 to 6."""

    def forward(
        self,
        obs: Dict,
        state: Any = None,
        info: Dict[str, Any] | None = None,
    ) -> Tuple[torch.Tensor, Any]:
        info = info or {}
        batch_size = obs.obs.shape[0]

        if self.padding_mask:
            mask = torch.as_tensor(obs.mask, dtype=torch.bool, device=self.device)
            # vvv only change vs upstream vvv
            mask = torch.sum(mask.reshape(batch_size, -1, N_ORIENTATIONS), dim=-1).bool()
        else:
            mask = None

        item_embedding, ems_embedding, hidden = self.preprocess(obs.obs, state, mask)
        item_embedding = self.layer_1(item_embedding)
        ems_embedding = self.layer_2(ems_embedding).permute(0, 2, 1)

        logits = torch.bmm(item_embedding, ems_embedding).reshape(batch_size, -1)
        return logits, hidden


class CriticHead6Ori(_gopt_model.CriticHead):
    """Upstream CriticHead with the same mask reshape widened from 2 to 6."""

    def forward(self, obs: Dict, **kwargs) -> torch.Tensor:  # type: ignore[override]
        batch_size = obs.obs.shape[0]
        mask = torch.as_tensor(obs.mask, dtype=torch.bool, device=self.device)
        mask = torch.sum(mask.reshape(batch_size, -1, N_ORIENTATIONS), dim=-1).bool()

        # Rest of the critic is the same as upstream — call the parent's
        # path by running its logic manually with our widened mask.
        # Upstream uses the preprocess + linear sequence; we recreate it
        # here using the superclass methods to avoid double-masking.
        item_embedding, ems_embedding, _ = self.preprocess(obs.obs, None, mask)
        # Match upstream pooling: sum item + ems (masked) and feed through
        # the critic's linear head. This replicates lines 210-218 of
        # vendor/GOPT/model.py.
        item_embedding = torch.sum(item_embedding, dim=-2)
        ems_embedding = torch.sum(ems_embedding * mask[..., None], dim=-2)
        value = self._critic_linear(torch.cat([item_embedding, ems_embedding], dim=-1))
        return value


def obs2input_6ori(
    obs: torch.Tensor,
    container_size: Sequence[int],
    place_gen: str = "EMS",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack a flat observation tensor into (heightmap, next_size_6ori, placements).

    Layout differs from upstream only in the next_size section: 18 floats
    (6 × 3) instead of 6 floats (2 × 3).
    """
    batch_size = obs.shape[0]
    L, W = container_size[0], container_size[1]
    hm = obs[:, : L * W].reshape((batch_size, 1, L, W))

    item_len = N_ORIENTATIONS * 3
    next_size = obs[:, L * W : L * W + item_len].reshape(
        (batch_size, N_ORIENTATIONS, 3)
    )

    if place_gen == "EMS":
        placements = obs[:, L * W + item_len:].reshape((batch_size, -1, 6))
    else:
        placements = obs[:, L * W + item_len:].reshape((batch_size, -1, 3))
    return hm, next_size, placements
