"""StablePacker: composites PackingEncoder + ActorHead + CriticHead.

This is the full neural network for the O4M-SP Dexterity adaptation.
It accepts the environment observation dict and returns log-probabilities
over actions (for the actor) and a state-value estimate (for the critic).

Observation dict keys (see src/rl/environment.py):
    bin_matrix        : (B, N_bin, 7) float32
    item_features     : (B, 5) float32
    candidate_features: (B, N_cand, 7) float32
    action_mask       : (B, N_cand) bool
    scalars           : (B, 3) float32  — density, max_x_norm, boxes_rem_norm
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from src.model.encoder import PackingEncoder
from src.model.actor_critic import ActorHead, CriticHead


class StablePacker(nn.Module):
    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        n_blocks: int = 8,
        ffn_dim: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = PackingEncoder(d_model, n_heads, n_blocks, ffn_dim, dropout)
        self.actor = ActorHead(d_model, n_heads, dropout)
        self.critic = CriticHead(d_model, dropout)

        # Scalars get fused into item_encoded before critic
        self.scalar_proj = nn.Linear(3, d_model)
        self.fusion_norm = nn.LayerNorm(d_model)

    def forward(self, obs: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        """
        Returns:
            log_probs : (B, N_cand) — log-probabilities over candidates
            values    : (B,)        — state value estimates
        """
        bin_matrix = obs["bin_matrix"]          # (B, N_bin, 7)
        item_features = obs["item_features"]    # (B, 5)
        cand_features = obs["candidate_features"]  # (B, N_cand, 7)
        action_mask = obs["action_mask"]        # (B, N_cand) bool
        scalars = obs["scalars"]                # (B, 3)

        bin_enc, item_enc, cand_enc = self.encoder(bin_matrix, item_features, cand_features)

        # Fuse scalar context (density, max_x, boxes_remaining) into global context
        scalar_emb = self.scalar_proj(scalars)  # (B, d_model)
        ctx = self.fusion_norm(item_enc + scalar_emb)  # (B, d_model)

        log_probs = self.actor(cand_enc, bin_enc, action_mask)
        values = self.critic(ctx)
        return log_probs, values

    def get_log_prob_and_value(
        self, obs: dict[str, Tensor], actions: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Used by the PPO update.

        Returns:
            log_probs_taken : (B,) — log π(a|s) for the taken actions
            entropy         : (B,) — policy entropy
            values          : (B,)
            log_probs_all   : (B, N) — full action log-probabilities (used by Policy Drifting)
        """
        log_probs_all, values = self.forward(obs)                  # (B, N), (B,)
        log_probs_taken = log_probs_all.gather(1, actions.unsqueeze(1)).squeeze(1)

        probs = log_probs_all.exp()
        # Use clamped log to avoid -inf * 0 = NaN in backward pass
        safe_log = probs.clamp(min=1e-8).log()
        entropy = -(probs * safe_log).sum(dim=-1)
        return log_probs_taken, entropy, values, log_probs_all

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
