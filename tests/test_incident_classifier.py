"""Tests for the incident classifier wrapper."""
import pytest

torch = pytest.importorskip("torch")

from src.models.incident_classifier import IncidentClassifier


def _model(**kwargs):
    defaults = dict(
        vocab_size=25,
        num_classes=6,
        embed_dim=32,
        num_heads=4,
        num_layers=2,
        ffn_dim=64,
        max_seq_len=16,
        dropout=0.0,
        pad_id=0,
    )
    defaults.update(kwargs)
    return IncidentClassifier(**defaults).eval()


def _batch(batch=4, seq=12, vocab=25, pad_from=9):
    ids = torch.randint(2, vocab, (batch, seq))
    mask = torch.ones(batch, seq, dtype=torch.long)
    ids[:, pad_from:] = 0
    mask[:, pad_from:] = 0
    return ids, mask


class TestIncidentClassifier:
    def test_output_shape_and_finite(self):
        model = _model()
        ids, mask = _batch()
        with torch.no_grad():
            logits = model(ids, mask)
        assert logits.shape == (4, 6)
        assert torch.isfinite(logits).all()

    def test_padding_invariance(self):
        torch.manual_seed(0)
        model = _model()
        ids, mask = _batch()
        ids_alt = ids.clone()
        ids_alt[:, 9:] = 7
        with torch.no_grad():
            a = model(ids, mask)
            b = model(ids_alt, mask)
        assert torch.allclose(a, b, atol=1e-6)

    def test_gradients_flow(self):
        model = _model()
        ids, mask = _batch()
        loss = model(ids, mask).mean()
        loss.backward()
        assert model.encoder.event_embed.weight.grad is not None
        assert model.head.net[-1].weight.grad is not None

    def test_parameter_count_compact(self):
        model = _model()
        assert 15_000 < model.count_parameters() < 100_000
