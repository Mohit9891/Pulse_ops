"""Tests for masked-event anomaly scoring and block aggregation."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.inference.scoring import (
    aggregate_to_blocks,
    calibrate_threshold,
    detect,
    load_transformer_checkpoint,
    score_event_ids,
)


class _PositionModel(torch.nn.Module):
    """Logits depend only on position: even -> event 2, odd -> event 3."""

    vocab = 5

    def forward(self, ids, mask):
        batch, seq_len = ids.shape
        logits = torch.zeros(batch, seq_len, self.vocab)
        for pos in range(seq_len):
            logits[:, pos, 2 if pos % 2 == 0 else 3] = 2.0
        return logits


def _expected_nll(true_ids, mask):
    """Reference mean NLL over real positions for the dummy model."""
    logits = _PositionModel()(torch.as_tensor(true_ids), torch.as_tensor(mask))
    nll = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        torch.as_tensor(true_ids).reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).view_as(torch.as_tensor(mask))
    real = torch.as_tensor(mask, dtype=nll.dtype)
    return (nll * real).sum(dim=1) / real.sum(dim=1)


class TestScoreEventIds:
    def test_matches_reference_nll(self):
        ids = np.array([[2, 3, 2, 0], [2, 0, 0, 0], [3, 2, 3, 2]])
        mask = np.array([[1, 1, 1, 0], [1, 0, 0, 0], [1, 1, 1, 1]])
        scores = score_event_ids(_PositionModel(), ids, mask, mask_id=4, batch_size=2)
        expected = _expected_nll(ids, mask).numpy()
        assert scores.shape == (3,)
        assert np.allclose(scores, expected, atol=1e-6)

    def test_padding_content_does_not_matter(self):
        mask = np.array([[1, 1, 0, 0]])
        ids_a = np.array([[2, 3, 0, 0]])
        ids_b = np.array([[2, 3, 4, 4]])  # garbage in padded slots
        a = score_event_ids(_PositionModel(), ids_a, mask, mask_id=4)
        b = score_event_ids(_PositionModel(), ids_b, mask, mask_id=4)
        assert np.allclose(a, b)

    def test_batching_does_not_change_scores(self):
        rng = np.random.default_rng(0)
        ids = rng.integers(2, 5, size=(7, 6))
        mask = np.ones((7, 6), dtype=np.int64)
        mask[3:, :] = 0
        ids[3:, :] = 0
        full = score_event_ids(_PositionModel(), ids, mask, mask_id=4, batch_size=64)
        chunked = score_event_ids(_PositionModel(), ids, mask, mask_id=4, batch_size=2)
        assert np.allclose(full, chunked)


class TestAggregation:
    def test_max_per_block(self):
        blocks = np.array(["b1", "b1", "b1", "b2", "b2"])
        scores = np.array([0.1, 0.5, 0.2, 0.3, 0.4])
        labels = np.array([0, 0, 0, 1, 1])
        out = aggregate_to_blocks(blocks, scores, labels)
        assert list(out["block_id"]) == ["b1", "b2"]
        assert list(out["score"]) == [0.5, 0.4]
        assert list(out["n_windows"]) == [3, 2]
        assert list(out["label"]) == [0, 1]

    def test_mean_aggregation(self):
        blocks = np.array(["b1", "b1", "b2"])
        scores = np.array([0.2, 0.6, 0.4])
        out = aggregate_to_blocks(blocks, scores, how="mean")
        assert out["score"].round(6).tolist() == [0.4, 0.4]
        assert "label" not in out.columns

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            aggregate_to_blocks(np.array(["a"]), np.array([1.0, 2.0]))
        with pytest.raises(ValueError):
            aggregate_to_blocks(np.array(["a"]), np.array([1.0]), labels=np.array([0, 1]))

    def test_invalid_how(self):
        with pytest.raises(ValueError):
            aggregate_to_blocks(np.array(["a"]), np.array([1.0]), how="median")


class TestThreshold:
    def test_percentile_threshold(self):
        normal = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        assert calibrate_threshold(normal, 50.0) == pytest.approx(0.3)
        assert calibrate_threshold(normal, 99.0) == pytest.approx(0.5, abs=0.01)

    def test_empty_scores_raise(self):
        with pytest.raises(ValueError):
            calibrate_threshold(np.array([]))

    def test_invalid_percentile(self):
        with pytest.raises(ValueError):
            calibrate_threshold(np.array([1.0]), 100.0)
        with pytest.raises(ValueError):
            calibrate_threshold(np.array([1.0]), 0.0)

    def test_detect(self):
        pred = detect(np.array([0.1, 0.5, 0.9]), threshold=0.5)
        assert pred.tolist() == [0, 1, 1]


class TestCheckpointLoading:
    def test_round_trip(self, tmp_path):
        from src.models.transformer import PulseOpsTransformer

        config = dict(
            vocab_size=8, embed_dim=16, num_heads=4, num_layers=1,
            ffn_dim=32, max_seq_len=6, dropout=0.0, pad_id=0,
        )
        model = PulseOpsTransformer(**config)
        path = tmp_path / "tiny.pt"
        torch.save(
            {
                "model_state": model.state_dict(),
                "config": config,
                "mask_id": 7,
                "epoch": 1,
                "val_loss": 1.5,
                "mask_ratio": 0.15,
                "seed": 42,
            },
            path,
        )
        loaded, checkpoint = load_transformer_checkpoint(str(path))
        assert checkpoint["mask_id"] == 7
        assert loaded.count_parameters() == model.count_parameters()
        ids = torch.randint(2, 7, (2, 6))
        mask = torch.ones(2, 6, dtype=torch.long)
        with torch.no_grad():
            assert torch.allclose(loaded(ids, mask), model(ids, mask), atol=1e-6)
