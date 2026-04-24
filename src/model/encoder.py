"""PackingEncoder — 8-block attention encoder from the O4M-SP paper.

Architecture (per block):
    1. Self-attention over bin_matrix (placed boxes + floor pseudo-row)
    2. Cross-attention: bin as Q, item embedding as K/V (item-conditioned)
    3. Feed-forward network (d_model → ffn_dim → d_model, GELU activation)
    4. Layer norm + residual connections around each sub-layer

Inputs:
    bin_matrix        : (B, N_bin, 7)  — placed boxes, floor row, zero-padded
    item_features     : (B, 5)         — current box dims/weight/volume
    candidate_features: (B, N_cand, 7) — EP candidate positions+dims+ori

Outputs:
    bin_encoded  : (B, N_bin, d_model) — contextualised bin embeddings
    item_encoded : (B, d_model)        — item embedding after cross-attention
    cand_encoded : (B, N_cand, d_model)— candidate embeddings (not attended in encoder)
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


class EncoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, item_kv: Tensor, key_pad_mask: Tensor | None = None) -> Tensor:
        """
        x         : (B, N_bin, d_model) — bin embeddings
        item_kv   : (B, 1, d_model)     — item embedding broadcast as K/V
        key_pad_mask: (B, N_bin) — True where row is padding (all-zero box)
        """
        # 1. self-attention over bin
        attn_out, _ = self.self_attn(x, x, x, key_padding_mask=key_pad_mask)
        x = self.norm1(x + self.dropout(attn_out))

        # 2. cross-attention: bin queries item context
        attn_out, _ = self.cross_attn(x, item_kv, item_kv)
        x = self.norm2(x + self.dropout(attn_out))

        # 3. FFN
        x = self.norm3(x + self.ffn(x))
        return x


class PackingEncoder(nn.Module):
    """8-block packing encoder as described in the O4M-SP paper."""

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        n_blocks: int = 8,
        ffn_dim: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model

        self.bin_proj = nn.Linear(7, d_model)
        self.item_proj = nn.Linear(5, d_model)
        self.cand_proj = nn.Linear(7, d_model)

        self.blocks = nn.ModuleList([
            EncoderBlock(d_model, n_heads, ffn_dim, dropout) for _ in range(n_blocks)
        ])

    def forward(
        self,
        bin_matrix: Tensor,          # (B, N_bin, 7)
        item_features: Tensor,       # (B, 5)
        candidate_features: Tensor,  # (B, N_cand, 7)
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Returns (bin_encoded, item_encoded, cand_encoded)."""
        B = bin_matrix.size(0)

        bin_emb = self.bin_proj(bin_matrix)                       # (B, N_bin, d)
        item_emb = self.item_proj(item_features).unsqueeze(1)     # (B, 1, d)
        cand_emb = self.cand_proj(candidate_features)             # (B, N_cand, d)

        # Padding mask: a row is padding if all 7 input features are zero
        pad_mask = (bin_matrix.abs().sum(-1) == 0)                # (B, N_bin) bool

        for block in self.blocks:
            bin_emb = block(bin_emb, item_emb, key_pad_mask=pad_mask)
            # item_emb stays the same (no update in this design — it's a static key)

        # item_encoded: mean of non-padded bin rows (global context for critic/actor)
        non_pad = (~pad_mask).float().unsqueeze(-1)               # (B, N_bin, 1)
        item_encoded = (bin_emb * non_pad).sum(1) / non_pad.sum(1).clamp(min=1)  # (B, d)

        return bin_emb, item_encoded, cand_emb
