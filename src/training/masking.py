"""Masking utilities for the masked-event objective (Phase 3).

Two mask modes:

- ``random_event_mask``: training. Keeps a fraction of real events per window
  and replaces them with <MASK>; only those positions contribute to the loss.
- ``mask_all_real``: scoring. Masks every real event in one forward pass and
  computes the model's surprise at the true events.

Padding (mask == 0) is never selected in either mode.
"""
from __future__ import annotations

import torch

IGNORE_INDEX = -100


def random_event_mask(
    event_ids: torch.Tensor,
    mask: torch.Tensor,
    mask_id: int,
    ratio: float = 0.15,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (masked_ids, labels) for one batch.

    labels are -100 everywhere except masked positions, so a single
    ``cross_entropy(..., ignore_index=-100)`` trains only on masked events.
    Each row masks at least one real event when ratio > 0.
    """
    if not (0.0 < ratio < 1.0):
        raise ValueError(f"mask ratio must be in (0, 1), got {ratio}")

    masked_ids = event_ids.clone()
    labels = torch.full_like(event_ids, IGNORE_INDEX)
    real_counts = mask.sum(dim=1)

    for row in range(event_ids.size(0)):
        n_real = int(real_counts[row])
        if n_real == 0:
            continue
        k = max(1, int(round(n_real * ratio)))
        k = min(k, n_real)
        perm = torch.randperm(n_real, generator=generator)[:k]
        positions = mask[row].nonzero(as_tuple=True)[0][perm]
        labels[row, positions] = event_ids[row, positions]
        masked_ids[row, positions] = mask_id
    return masked_ids, labels


def mask_all_real(
    event_ids: torch.Tensor, mask: torch.Tensor, mask_id: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mask every real position (scoring mode). Returns (masked_ids, true_ids)."""
    masked_ids = event_ids.clone()
    masked_ids[mask.bool()] = mask_id
    return masked_ids, event_ids
