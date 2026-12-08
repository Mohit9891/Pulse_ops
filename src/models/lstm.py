"""LSTM baseline (optional deep-learning comparison, plan Section 7.3).

A supervised sequence classifier: embedding -> LSTM -> masked mean pool -> head.
Kept deliberately simple; the Transformer is the project's main model.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class PulseOpsLSTM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        num_layers: int = 1,
        num_classes: int = 2,
        dropout: float = 0.1,
        pad_id: int = 0,
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim, num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, event_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Return class logits [B, num_classes]."""
        embedded = self.embed(event_ids)          # [B, L, E]
        outputs, _ = self.lstm(embedded)          # [B, L, H]
        weights = mask.unsqueeze(-1).to(outputs.dtype)
        pooled = (outputs * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        return self.head(pooled)
