"""Sequence generation: sessions -> sliding windows -> padding/masks -> split.

Key invariants (each asserted here and tested in tests/):
- every window belongs to exactly ONE block (session)
- all windows of a block share the same label and the same split side
- train/val/test are disjoint by block id  (leak-proof, plan Section 5.1)
- shorter sequences are padded with pad_id=0 and get a binary mask
  (1 = real event, 0 = padding)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.event_mapping import EventVocab


def _window_segments(n: int, size: int, stride: int) -> list[tuple[int, int]]:
    """Return (start, length) spans for one session, matching sliding_windows."""
    if n <= size:
        return [(0, n)]
    segments: list[tuple[int, int]] = []
    start = 0
    covered = 0
    while True:
        length = min(size, n - start)
        if length < size and start > 0 and start + length <= covered:
            break
        segments.append((start, length))
        covered = start + length
        if length < size:
            break
        start += stride
        if start >= n:
            break
    return segments


def sliding_windows(
    events: list[int], size: int, stride: int = 4, pad_id: int = 0
) -> list[tuple[list[int], list[int]]]:
    """Chop one session into overlapping fixed-size windows.

    Returns list of (window_ids, mask) pairs. A session shorter than ``size``
    yields a single padded window. A trailing partial window that adds no new
    events (fully covered by the previous window) is skipped to avoid
    duplicate content.
    """
    if size < 1 or stride < 1:
        raise ValueError(f"window size/stride must be >= 1, got {size}/{stride}")
    if not events:
        raise ValueError("cannot build windows from an empty session")

    windows: list[tuple[list[int], list[int]]] = []
    for start, length in _window_segments(len(events), size, stride):
        chunk = events[start : start + length]
        mask = [1] * len(chunk) + [0] * (size - len(chunk))
        ids = list(chunk) + [pad_id] * (size - len(chunk))
        windows.append((ids, mask))
    return windows


def build_windows(
    sequences: pd.DataFrame,
    vocab: EventVocab,
    window_size: int = 16,
    stride: int = 4,
) -> pd.DataFrame:
    required = {"block_id", "events", "label"}
    missing = required - set(sequences.columns)
    if missing:
        raise ValueError(f"sequences DataFrame missing columns: {sorted(missing)}")

    rows: list[dict] = []
    window_id = 0
    for block_id, events, label in zip(sequences["block_id"], sequences["events"], sequences["label"]):
        encoded = vocab.encode(list(events))
        for ids, mask in sliding_windows(encoded, window_size, stride, pad_id=vocab.pad_id):
            rows.append(
                {
                    "window_id": window_id,
                    "block_id": block_id,
                    "label": int(label),
                    "event_ids": ids,
                    "mask": mask,
                }
            )
            window_id += 1
    return pd.DataFrame(rows, columns=["window_id", "block_id", "label", "event_ids", "mask"])


def build_window_arrays(
    sequences: pd.DataFrame,
    vocab: EventVocab,
    window_size: int = 16,
    stride: int = 4,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Memory-efficient window builder for the full dataset.

    Returns ``(ids, masks, meta)`` where ids/masks are dense arrays of shape
    ``[n_windows, window_size]`` (int32 / int8) and meta has one row per
    window: window_id, block_id, label. Python lists are never materialized
    for all windows, which keeps a ~4M-window dataset in ~300 MB instead of
    several GB.
    """
    required = {"block_id", "events", "label"}
    missing = required - set(sequences.columns)
    if missing:
        raise ValueError(f"sequences DataFrame missing columns: {sorted(missing)}")

    events_col = sequences["events"].tolist()
    labels = sequences["label"].to_numpy(dtype=np.int8)
    block_col = sequences["block_id"].to_numpy()

    total = sum(len(_window_segments(len(ev), window_size, stride)) for ev in events_col)
    ids = np.full((total, window_size), vocab.pad_id, dtype=np.int32)
    masks = np.zeros((total, window_size), dtype=np.int8)

    row = 0
    for block_id, events, label in zip(block_col, events_col, labels):
        encoded = vocab.encode(list(events))
        n = len(encoded)
        for start, length in _window_segments(n, window_size, stride):
            ids[row, :length] = encoded[start : start + length]
            masks[row, :length] = 1
            row += 1
    assert row == total, f"window count mismatch: filled {row}, reserved {total}"

    meta = pd.DataFrame(
        {
            "window_id": np.arange(total, dtype=np.int64),
            "block_id": np.repeat(block_col, [len(_window_segments(len(ev), window_size, stride)) for ev in events_col]),
            "label": np.repeat(labels, [len(_window_segments(len(ev), window_size, stride)) for ev in events_col]),
        }
    )
    return ids, masks, meta


def split_by_block(
    sequences: pd.DataFrame,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> dict[str, set[str]]:
    """Split BLOCKS (not windows!) into train/val/test, stratified by label.

    Returns a dict of sets: {'train': {...}, 'val': {...}, 'test': {...}}.
    Overlapping windows of one block can never end up in different splits,
    because the unit of splitting is the block itself.
    """
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError(f"split ratios must sum to 1.0, got {ratios}")

    # stratify by session-level label so val/test keep enough anomalies
    labels = sequences["label"].to_numpy()
    block_ids = sequences["block_id"].to_numpy()

    train_ratio, val_ratio, _ = ratios
    train_blocks, rest_blocks, _train_labels, rest_labels = _stratified_split(
        block_ids, labels, train_size=train_ratio, seed=seed
    )
    # re-normalize val share against the remainder
    val_fraction = val_ratio / (val_ratio + ratios[2])
    val_blocks, test_blocks, _, _ = _stratified_split(
        rest_blocks, rest_labels, train_size=val_fraction, seed=seed + 1
    )

    split = {"train": set(train_blocks), "val": set(val_blocks), "test": set(test_blocks)}

    # ---- hard leakage assertions ----
    assert not (split["train"] & split["val"]), "train/val block overlap (leakage!)"
    assert not (split["train"] & split["test"]), "train/test block overlap (leakage!)"
    assert not (split["val"] & split["test"]), "val/test block overlap (leakage!)"
    assert split["train"] | split["val"] | split["test"] == set(block_ids), "split lost blocks"
    return split


def _stratified_split(
    ids: np.ndarray, labels: np.ndarray, train_size: float, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stratified single split without sklearn (keeps Phase 1 dependency-light).

    Guarantees: for every label class with >= 3 members, train gets at most
    ``n-2`` so that val and test each receive at least one member.
    """
    rng = np.random.default_rng(seed)
    train_mask = np.zeros(len(ids), dtype=bool)
    for label_value in np.unique(labels):
        idx = np.where(labels == label_value)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_train = int(round(len(idx) * train_size))
        if n >= 3:
            n_train = min(n_train, n - 2)  # reserve >=1 for val and >=1 for test
        elif n == 2:
            n_train = min(n_train, 1)
        n_train = max(n_train, 1) if n >= 2 else n_train
        train_mask[idx[:n_train]] = True
    return ids[train_mask], ids[~train_mask], labels[train_mask], labels[~train_mask]


def assign_windows(
    windows: pd.DataFrame, split: dict[str, set[str]]
) -> pd.DataFrame:
    """Add a 'split' column to the window table from a block-level split."""
    block_to_split = {
        block: name for name, blocks in split.items() for block in blocks
    }
    windows = windows.copy()
    windows["split"] = windows["block_id"].map(block_to_split)
    if windows["split"].isna().any():
        raise ValueError("window references a block missing from the split")
    return windows


def save_split(split: dict[str, set[str]], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {name: sorted(blocks) for name, blocks in split.items()}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_split(path: str | Path) -> dict[str, set[str]]:
    with open(path, "r", encoding="utf-8") as f:
        return {name: set(blocks) for name, blocks in json.load(f).items()}
