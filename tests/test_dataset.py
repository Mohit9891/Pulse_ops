"""Tests for the PyTorch dataset wrapper (shape and mask contracts)."""
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from src.features.dataset import PulseOpsWindowDataset
from src.features.event_mapping import EventVocab
from src.features.sequence_builder import assign_windows, build_windows, split_by_block


def _make_windows():
    vocab = EventVocab()
    for e in ("E1", "E2", "E3"):
        vocab.add(e)
    sessions = pd.DataFrame(
        {
            "block_id": [f"blk_{i}" for i in range(6)],
            "events": [["E1", "E2", "E3"]] * 6,
            "label": [0, 0, 0, 1, 1, 1],
        }
    )
    split = split_by_block(sessions, seed=42)
    windows = build_windows(sessions, vocab, window_size=4, stride=2)
    return assign_windows(windows, split)


class TestDataset:
    def test_shapes(self):
        windows = _make_windows()
        ds = PulseOpsWindowDataset(windows)
        item = ds[0]
        assert item["event_ids"].shape == (4,)
        assert item["mask"].shape == (4,)
        assert item["label"].dtype == torch.int64
        assert len(ds) == len(windows)

    def test_split_filtering(self):
        windows = _make_windows()
        ds = PulseOpsWindowDataset(windows, split="train")
        assert len(ds) > 0
        assert set(np.asarray([ds[i]["label"].item() for i in range(len(ds))])) <= {0, 1}

    def test_empty_split_raises(self):
        with pytest.raises(ValueError):
            PulseOpsWindowDataset(_make_windows(), split="nonexistent")

    def test_no_split_column_raises(self):
        with pytest.raises(ValueError):
            PulseOpsWindowDataset(pd.DataFrame({"window_id": [0]}))


class TestArrayDataset:
    def test_from_arrays_round_trip(self, tmp_path):
        from src.features.sequence_builder import build_window_arrays

        vocab = EventVocab()
        for e in ("E1", "E2", "E3"):
            vocab.add(e)
        sessions = pd.DataFrame(
            {
                "block_id": [f"blk_{i}" for i in range(8)],
                "events": [["E1", "E2", "E3", "E1", "E2"]] * 8,
                "label": [0, 0, 0, 0, 1, 1, 1, 1],
            }
        )
        split = split_by_block(sessions, seed=42)
        ids, masks, meta = build_window_arrays(sessions, vocab, window_size=4, stride=2)
        meta = assign_windows(meta, split)

        np.save(tmp_path / "ids.npy", ids)
        np.save(tmp_path / "masks.npy", masks)
        meta.to_parquet(tmp_path / "meta.parquet", index=False)

        ds = PulseOpsWindowDataset.from_arrays(
            tmp_path / "meta.parquet", tmp_path / "ids.npy", tmp_path / "masks.npy"
        )
        assert len(ds) == len(meta)
        item = ds[0]
        assert item["event_ids"].shape == (4,)
        assert item["mask"].dtype == torch.int64

        train_ds = PulseOpsWindowDataset.from_arrays(
            tmp_path / "meta.parquet", tmp_path / "ids.npy", tmp_path / "masks.npy", split="train"
        )
        assert len(train_ds) == int((meta["split"] == "train").sum())
