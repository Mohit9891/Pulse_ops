"""Transformer encoder + incident-classification head (Phase 3).

The encoder is the same hand-built ``PulseOpsTransformer`` used for
masked-event anomaly detection, but here it is trained end-to-end on labelled
synthetic incidents. The synthetic event vocabulary differs from HDFS, so a
separate encoder is trained rather than reusing the HDFS checkpoint.

    event ids -> encoder -> masked mean pooling -> IncidentClassificationHead
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.models.classification_head import IncidentClassificationHead
from src.models.transformer import PulseOpsTransformer


class IncidentClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embed_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        ffn_dim: int = 128,
        max_seq_len: int = 64,
        dropout: float = 0.1,
        pad_id: int = 0,
    ):
        super().__init__()
        self.encoder = PulseOpsTransformer(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            ffn_dim=ffn_dim,
            max_seq_len=max_seq_len,
            dropout=dropout,
            pad_id=pad_id,
        )
        self.head = IncidentClassificationHead(embed_dim, num_classes, dropout)

    def forward(self, event_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Return class logits [B, num_classes]."""
        return self.head(self.encoder.pooled(event_ids, mask))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
