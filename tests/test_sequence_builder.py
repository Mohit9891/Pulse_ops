"""Tests for sliding windows, padding/masks, and the leak-proof split."""
import numpy as np
import pandas as pd
import pytest

from src.features.event_mapping import EventVocab
from src.features.sequence_builder import (
    assign_windows,
    build_windows,
    load_split,
    save_split,
    sliding_windows,
    split_by_block,
)


def _make_vocab(events=("E1", "E2", "E3")):
    vocab = EventVocab()
    for e in events:
        vocab.add(e)
    return vocab


def _make_sequences(n_normal=10, n_anomaly=4, session_len=12):
    rows = []
    for i in range(n_normal):
        rows.append({"block_id": f"blk_normal_{i}", "events": ["E1", "E2", "E3"] * session_len, "label": 0})
    for i in range(n_anomaly):
        rows.append({"block_id": f"blk_anom_{i}", "events": ["E2", "E1"] * session_len, "label": 1})
    return pd.DataFrame(rows)


class TestSlidingWindows:
    def test_short_session_padded(self):
        windows = sliding_windows([1, 2, 3], size=5, stride=4, pad_id=0)
        assert len(windows) == 1
        ids, mask = windows[0]
        assert ids == [1, 2, 3, 0, 0]
        assert mask == [1, 1, 1, 0, 0]

    def test_exact_fit_no_padding(self):
        windows = sliding_windows([1, 2, 3, 4, 5], size=5, stride=4)
        ids, mask = windows[0]
        assert ids == [1, 2, 3, 4, 5]
        assert mask == [1, 1, 1, 1, 1]

    def test_overlap_stride(self):
        windows = sliding_windows([1, 2, 3, 4, 5, 6], size=4, stride=2)
        starts = [w[0][0] for w in windows]
        assert starts == [1, 3]  # trailing [5,6] fully covered by window 2 -> skipped
        assert all(len(ids) == 4 for ids, _ in windows)
        assert windows[1][0] == [3, 4, 5, 6]

    def test_empty_session_raises(self):
        with pytest.raises(ValueError):
            sliding_windows([], size=4)

    def test_invalid_size_raises(self):
        with pytest.raises(ValueError):
            sliding_windows([1, 2], size=0)


class TestBuildWindows:
    def test_shapes_and_labels(self):
        vocab = _make_vocab()
        sessions = pd.DataFrame(
            [
                {"block_id": "blk_1", "events": ["E1", "E2", "E3", "E1"], "label": 0},
                {"block_id": "blk_2", "events": ["E2", "E1"], "label": 1},
            ]
        )
        windows = build_windows(sessions, vocab, window_size=4, stride=2)
        assert list(windows.columns) == ["window_id", "block_id", "label", "event_ids", "mask"]
        assert set(windows["label"]) == {0, 1}
        # every window row has fixed-length ids and mask
        assert all(len(r) == 4 for r in windows["event_ids"])
        assert all(len(m) == 4 for m in windows["mask"])

    def test_ids_are_encoded_with_pad_zero(self):
        vocab = _make_vocab()
        sessions = pd.DataFrame([{"block_id": "blk_1", "events": ["E1", "E2"], "label": 0}])
        windows = build_windows(sessions, vocab, window_size=4, stride=2)
        ids = windows.iloc[0]["event_ids"]
        mask = windows.iloc[0]["mask"]
        assert ids[2:] == [0, 0]          # padding uses id 0
        assert mask == [1, 1, 0, 0]
        assert vocab.decode([i for i in ids[:2]]) == ["E1", "E2"]

    def test_missing_columns_raise(self):
        with pytest.raises(ValueError):
            build_windows(pd.DataFrame({"block_id": ["x"]}), _make_vocab())


class TestLeakProofSplit:
    def test_blocks_are_disjoint(self):
        sessions = _make_sequences()
        split = split_by_block(sessions, ratios=(0.7, 0.15, 0.15), seed=42)
        assert not (split["train"] & split["val"])
        assert not (split["train"] & split["test"])
        assert not (split["val"] & split["test"])
        assert split["train"] | split["val"] | split["test"] == set(sessions["block_id"])

    def test_blocks_never_split_across_sets(self):
        """The core leakage test: a block's windows all share one split."""
        sessions = _make_sequences()
        vocab = _make_vocab()
        split = split_by_block(sessions, seed=42)
        windows = assign_windows(build_windows(sessions, vocab, window_size=8, stride=4), split)
        counts = windows.groupby("block_id")["split"].nunique()
        assert (counts == 1).all()

    def test_stratification_preserves_labels(self):
        sessions = _make_sequences()
        split = split_by_block(sessions, seed=42)
        labels = dict(zip(sessions["block_id"], sessions["label"]))
        for name in ("train", "val", "test"):
            lbls = [labels[b] for b in split[name]]
            assert len(set(lbls)) == 2, f"{name} lost a label class"

    def test_ratios_sum_validation(self):
        sessions = _make_sequences()
        with pytest.raises(ValueError):
            split_by_block(sessions, ratios=(0.5, 0.2, 0.2))

    def test_split_round_trip(self, tmp_path):
        sessions = _make_sequences()
        split = split_by_block(sessions, seed=42)
        path = tmp_path / "split.json"
        save_split(split, path)
        loaded = load_split(path)
        assert loaded == split


class TestEndToEndLabelConsistency:
    def test_anomalous_block_labels_propagate_to_windows(self):
        sessions = _make_sequences(n_normal=6, n_anomaly=2)
        vocab = _make_vocab()
        split = split_by_block(sessions, seed=42)
        windows = assign_windows(build_windows(sessions, vocab, window_size=8, stride=8), split)
        merged = windows.merge(sessions[["block_id", "label"]], on="block_id", suffixes=("", "_session"))
        assert (merged["label"] == merged["label_session"]).all()


class TestWindowArrays:
    def test_dense_arrays_match_list_builder(self):
        from src.features.sequence_builder import build_window_arrays

        sessions = _make_sequences(n_normal=4, n_anomaly=2)
        vocab = _make_vocab()
        df = build_windows(sessions, vocab, window_size=8, stride=4)
        ids, masks, meta = build_window_arrays(sessions, vocab, window_size=8, stride=4)

        assert ids.shape == (len(df), 8)
        assert masks.shape == (len(df), 8)
        assert (ids == np.stack(df["event_ids"].tolist())).all()
        assert (masks == np.stack(df["mask"].tolist())).all()
        assert meta["block_id"].tolist() == df["block_id"].tolist()
        assert meta["label"].tolist() == df["label"].tolist()

    def test_zero_padding_and_ones_mask(self):
        from src.features.sequence_builder import build_window_arrays

        sessions = pd.DataFrame(
            [{"block_id": "blk_1", "events": ["E1", "E2"], "label": 0}]
        )
        ids, masks, meta = build_window_arrays(sessions, _make_vocab(), window_size=6, stride=4)
        assert ids.shape == (1, 6)
        assert (ids[0, 2:] == 0).all()
        assert (masks[0] == [1, 1, 0, 0, 0, 0]).all()
