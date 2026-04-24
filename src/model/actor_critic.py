"""ActorHead and CriticHead for the O4M-SP packing policy.

ActorHead
---------
Scores each candidate placement by attending candidate embeddings (Q) over
the encoded bin context (K, V), then passing the attended representation
through a 2-layer GELU MLP to produce a scalar logit per candidate.
The masked softmax ensures only valid placements get probability mass.

CriticHead
----------
Takes the pooled global context (item_encoded from the encoder) and passes
it through a 2-layer GELU MLP to produce a state-value estimate.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class ActorHead(nn.Module):
    def __init__(self, d_model: int = 256, n_heads: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        # Cross-attention: candidate queries attend to bin context
        self.cand_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        # 2-layer GELU MLP → scalar logit
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(
        self,
        cand_encoded: Tensor,   # (B, N_cand, d_model)
        bin_encoded: Tensor,    # (B, N_bin, d_model)
        action_mask: Tensor,    # (B, N_cand) bool — True where action is valid
    ) -> Tensor:
        """Returns log-probabilities (B, N_cand)."""
        attn_out, _ = self.cand_attn(cand_encoded, bin_encoded, bin_encoded)
        cand_ctx = self.norm(cand_encoded + attn_out)              # (B, N_cand, d)

        logits = self.mlp(cand_ctx).squeeze(-1)                    # (B, N_cand)

        # Mask invalid actions with -inf before softmax
        logits = logits.masked_fill(~action_mask, float("-inf"))
        log_probs = F.log_softmax(logits, dim=-1)
        return log_probs


class CriticHead(nn.Module):
    def __init__(self, d_model: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, item_encoded: Tensor) -> Tensor:
        """Returns state values (B,)."""
        return self.mlp(item_encoded).squeeze(-1)
