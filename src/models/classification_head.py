"""Classification head for incident categories (Phase 3).

Attaches to a pooled encoder representation (Transformer or LSTM). Incident
labels come from the synthetic microservices environment; this module is
architecture only until Phase 3 training.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class IncidentClassificationHead(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, input_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(input_dim, num_classes),
        )

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        """pooled: [B, D] -> class logits [B, num_classes]."""
        return self.net(pooled)
