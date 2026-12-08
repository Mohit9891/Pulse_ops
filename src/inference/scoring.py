"""Anomaly scoring with the masked-event objective (Phase 3).

A window's anomaly score is the model's **mean negative log-likelihood of the
true events when every real event is masked**:

    score = -(1/n_real) * sum_i log P(event_i | context with all events masked)

Normal event sequences were seen during training, so the model predicts them
with low surprise (low NLL). Anomalous sequences contain event orderings and
co-occurrences the model never learned, producing high NLL. No labels are used,
matching the unsupervised Isolation Forest comparison.

Aggregation: a block (session) produces several overlapping windows; the block
score is the **max** window score, because an anomaly anywhere in a session is
enough to mark the block. Thresholds are calibrated on validation-NORMAL block
scores only (test labels are never used).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.features.dataset import PulseOpsWindowDataset
from src.models.transformer import PulseOpsTransformer
from src.training.masking import mask_all_real


@torch.no_grad()
def score_event_ids(
    model: PulseOpsTransformer,
    event_ids: np.ndarray | torch.Tensor,
    masks: np.ndarray | torch.Tensor,
    mask_id: int,
    batch_size: int = 512,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Per-window mean masked-event NLL, higher = more anomalous.

    event_ids/masks: [n_windows, seq_len] int arrays. Returns float64 [n].
    """
    model.eval()
    ids = torch.as_tensor(np.asarray(event_ids), dtype=torch.long, device=device)
    msk = torch.as_tensor(np.asarray(masks), dtype=torch.long, device=device)
    if ids.shape != msk.shape:
        raise ValueError(f"event_ids {tuple(ids.shape)} != masks {tuple(msk.shape)}")

    n = ids.size(0)
    out = np.empty(n, dtype=np.float64)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch_ids, batch_mask = ids[start:end], msk[start:end]
        masked, true_ids = mask_all_real(batch_ids, batch_mask, mask_id)
        logits = model(masked, batch_mask)  # [B, L, V]
        nll = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            true_ids.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).view_as(batch_mask)
        real = batch_mask.to(nll.dtype)
        scores = (nll * real).sum(dim=1) / real.sum(dim=1).clamp(min=1.0)
        out[start:end] = scores.detach().cpu().numpy()
    return out


def score_dataset(
    model: PulseOpsTransformer,
    dataset: PulseOpsWindowDataset,
    mask_id: int,
    batch_size: int = 512,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Score every window in a dense-array dataset."""
    return score_event_ids(
        model,
        dataset.event_ids,
        dataset.masks,
        mask_id,
        batch_size=batch_size,
        device=device,
    )


def aggregate_to_blocks(
    block_ids: np.ndarray,
    window_scores: np.ndarray,
    labels: np.ndarray | None = None,
    how: str = "max",
) -> pd.DataFrame:
    """Collapse window scores to one score per block (session).

    Returns columns: block_id, score, n_windows [, label].
    """
    if len(block_ids) != len(window_scores):
        raise ValueError("block_ids and window_scores must have the same length")
    if how not in {"max", "mean"}:
        raise ValueError(f"aggregation must be 'max' or 'mean', got {how}")

    frame = pd.DataFrame({"block_id": block_ids, "window_score": window_scores})
    if labels is not None:
        if len(labels) != len(block_ids):
            raise ValueError("labels must match block_ids length")
        frame["label"] = labels

    grouped = frame.groupby("block_id", sort=False)["window_score"]
    result = grouped.agg(**{"score": how, "n_windows": "size"}).reset_index()

    if labels is not None:
        # every window of a block shares the block label (Phase 1 invariant)
        label_per_block = frame.groupby("block_id", sort=False)["label"].first()
        result["label"] = result["block_id"].map(label_per_block).astype(int)
    return result


def calibrate_threshold(normal_scores: np.ndarray, percentile: float = 99.0) -> float:
    """Threshold from validation-NORMAL block scores only."""
    if len(normal_scores) == 0:
        raise ValueError("cannot calibrate a threshold without normal scores")
    if not 0.0 < percentile < 100.0:
        raise ValueError(f"percentile must be in (0, 100), got {percentile}")
    return float(np.percentile(normal_scores, percentile))


def detect(scores: np.ndarray, threshold: float) -> np.ndarray:
    """Binary predictions: 1 = anomaly."""
    return (np.asarray(scores) >= threshold).astype(int)


def load_transformer_checkpoint(
    checkpoint_path: str, device: str | torch.device = "cpu"
) -> tuple[PulseOpsTransformer, dict]:
    """Rebuild the model from a training checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = PulseOpsTransformer(**checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint
