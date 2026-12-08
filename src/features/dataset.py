"""PyTorch-ready dataset over the Phase 1 window artifacts.

Two layouts are supported:

1. Dense arrays (production, full dataset):
       windows_ids.npy   int32 [n_windows, window_size]
       windows_masks.npy int8  [n_windows, window_size]
       windows_meta.parquet  (window_id, block_id, label, split)
   Use ``PulseOpsWindowDataset.from_arrays(...)``.

2. A single DataFrame with list columns (small runs / unit tests):
       window_id, block_id, label, event_ids, mask [, split]

The model reads ONLY these artifacts — never raw logs (plan Section 3).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class PulseOpsWindowDataset(Dataset):
    """Fixed-size windows of event ids + attention masks (+ labels)."""

    REQUIRED_COLUMNS = {"window_id", "block_id", "label", "event_ids", "mask"}

    def __init__(self, windows: pd.DataFrame, split: str | None = None):
        missing = self.REQUIRED_COLUMNS - set(windows.columns)
        if missing:
            raise ValueError(f"windows DataFrame missing columns: {sorted(missing)}")
        if split is not None:
            if "split" not in windows.columns:
                raise ValueError("split filtering requires the 'split' column (run assign_windows)")
            windows = windows[windows["split"] == split].reset_index(drop=True)
        if len(windows) == 0:
            raise ValueError("empty dataset: no windows for the requested split")

        self.window_ids = windows["window_id"].to_numpy()
        self.block_ids = windows["block_id"].to_numpy()
        self.labels = windows["label"].to_numpy(dtype=np.int64)
        self.event_ids = np.asarray(windows["event_ids"].tolist(), dtype=np.int64)
        self.masks = np.asarray(windows["mask"].tolist(), dtype=np.int64)

    @classmethod
    def from_arrays(
        cls,
        meta: pd.DataFrame | str | Path,
        ids: np.ndarray | str | Path,
        masks: np.ndarray | str | Path,
        split: str | None = None,
    ) -> "PulseOpsWindowDataset":
        """Build from the dense-array artifact layout (full dataset)."""
        if not isinstance(meta, pd.DataFrame):
            meta = pd.read_parquet(meta)
        if not isinstance(ids, np.ndarray):
            ids = np.load(ids)
        if not isinstance(masks, np.ndarray):
            masks = np.load(masks)

        obj = cls.__new__(cls)
        obj._init_arrays(meta, ids, masks, split)
        return obj

    def _init_arrays(
        self,
        meta: pd.DataFrame,
        ids: np.ndarray,
        masks: np.ndarray,
        split: str | None,
    ) -> None:
        if not (len(meta) == len(ids) == len(masks)):
            raise ValueError(
                f"artifact length mismatch: meta={len(meta)}, ids={len(ids)}, masks={len(masks)}"
            )
        if split is not None:
            if "split" not in meta.columns:
                raise ValueError("split filtering requires the 'split' column (run assign_windows)")
            keep = (meta["split"] == split).to_numpy()
            meta, ids, masks = meta[keep].reset_index(drop=True), ids[keep], masks[keep]
        if len(meta) == 0:
            raise ValueError("empty dataset: no windows for the requested split")

        self.window_ids = meta["window_id"].to_numpy()
        self.block_ids = meta["block_id"].to_numpy()
        self.labels = meta["label"].to_numpy(dtype=np.int64)
        self.event_ids = ids.astype(np.int64, copy=False)
        self.masks = masks.astype(np.int64, copy=False)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "event_ids": torch.from_numpy(self.event_ids[idx]),
            "mask": torch.from_numpy(self.masks[idx]),
            "label": torch.tensor(self.labels[idx]),
        }

    @classmethod
    def from_parquet(cls, path: str | Path, split: str | None = None) -> "PulseOpsWindowDataset":
        windows = pd.read_parquet(path)
        return cls(windows, split=split)
