"""Traditional ML baselines for log anomaly detection.

Two baselines from the project plan (Section 7):

1. Isolation Forest on event-frequency vectors (unsupervised)
   - fit on NORMAL training sessions only
   - anomaly score = -score_samples (higher = more anomalous)
   - threshold calibrated on VALIDATION-NORMAL scores (never test labels)

2. TF-IDF + Logistic Regression (supervised)
   - each session becomes a bag of event ids + bigrams
   - trained on train labels, class-balanced

Both operate at BLOCK (session) level, matching the leak-proof split unit.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.features.event_mapping import EventVocab


# --------------------------------------------------------------------------
# Feature builders
# --------------------------------------------------------------------------
def build_count_matrix(events: list[list[str]], vocab: EventVocab) -> np.ndarray:
    """Session-level event-frequency vectors of shape [n_sessions, vocab_size].

    Column j = number of occurrences of event id j. Column 0 (PAD) is unused.
    Ordering is discarded — this is precisely the baseline's limitation.
    """
    matrix = np.zeros((len(events), vocab.size), dtype=np.float32)
    for row, session in enumerate(events):
        for event in session:
            matrix[row, vocab.encode([event])[0]] += 1.0
    return matrix


def build_tfidf_text(events: list[str]) -> str:
    """Turn one session's event list into a whitespace token string."""
    return " ".join(events)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def evaluate_scores(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """Threshold-dependent + threshold-free anomaly metrics."""
    from sklearn.metrics import (
        average_precision_score,
        confusion_matrix,
        precision_recall_fscore_support,
        roc_auc_score,
    )

    pred = (scores >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, pred, average="binary", zero_division=0
    )
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    return {
        "threshold": float(threshold),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "pr_auc": round(float(average_precision_score(y_true, scores)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 4),
        "confusion_matrix": cm.tolist(),  # [[TN, FP], [FN, TP]]
        "n": int(len(y_true)),
        "n_positive": int(y_true.sum()),
    }


def evaluate_predictions(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict:
    """Supervised metrics at a probability threshold (plus PR-AUC)."""
    return evaluate_scores(y_true, probs, threshold)
