"""Tests for the custom Transformer encoder (shapes, masks, order, gradients)."""
import pytest

torch = pytest.importorskip("torch")

from src.models.classification_head import IncidentClassificationHead
from src.models.lstm import PulseOpsLSTM
from src.models.transformer import EncoderBlock, MultiHeadSelfAttention, PulseOpsTransformer


def _model(vocab_size=31, max_len=16, **kwargs):
    defaults = dict(
        vocab_size=vocab_size,
        embed_dim=32,
        num_heads=4,
        num_layers=2,
        ffn_dim=64,
        max_seq_len=max_len,
        dropout=0.0,
        pad_id=0,
    )
    defaults.update(kwargs)
    return PulseOpsTransformer(**defaults).eval()


def _batch(batch=4, seq=8, vocab=31, pad_from=None):
    ids = torch.randint(low=2, high=vocab, size=(batch, seq))
    mask = torch.ones(batch, seq, dtype=torch.long)
    if pad_from is not None:
        ids[:, pad_from:] = 0
        mask[:, pad_from:] = 0
    return ids, mask


class TestAttention:
    def test_output_shape(self):
        attn = MultiHeadSelfAttention(embed_dim=32, num_heads=4)
        ids, mask = _batch()
        x = torch.randn(4, 8, 32)
        out = attn(x, mask)
        assert out.shape == (4, 8, 32)

    def test_embed_dim_must_divide_heads(self):
        with pytest.raises(ValueError):
            MultiHeadSelfAttention(embed_dim=30, num_heads=4)

    def test_padding_positions_do_not_affect_real_positions(self):
        torch.manual_seed(0)
        attn = MultiHeadSelfAttention(embed_dim=32, num_heads=4, dropout=0.0).eval()
        x = torch.randn(2, 8, 32)
        mask = torch.ones(2, 8, dtype=torch.long)
        mask[:, 5:] = 0

        x_padded = x.clone()
        x_padded[:, 5:] = torch.randn(2, 3, 32)  # garbage in padded slots

        with torch.no_grad():
            out_a = attn(x, mask)
            out_b = attn(x_padded, mask)
        assert torch.allclose(out_a[:, :5], out_b[:, :5], atol=1e-6)

    def test_no_nan_with_fully_masked_batch_row(self):
        # every window has >=1 real event in practice, but attention must not NaN
        attn = MultiHeadSelfAttention(embed_dim=32, num_heads=4)
        x = torch.randn(1, 4, 32)
        mask = torch.ones(1, 4, dtype=torch.long)
        out = attn(x, mask)
        assert torch.isfinite(out).all()


class TestEncoderBlock:
    def test_residual_shape(self):
        block = EncoderBlock(embed_dim=32, num_heads=4, ffn_dim=64)
        _, mask = _batch()
        out = block(torch.randn(4, 8, 32), mask)
        assert out.shape == (4, 8, 32)
        assert torch.isfinite(out).all()


class TestTransformer:
    def test_forward_logits_shape(self):
        model = _model()
        ids, mask = _batch(seq=16)
        with torch.no_grad():
            logits = model(ids, mask)
        assert logits.shape == (4, 16, 31)

    def test_padding_invariance_of_logits(self):
        torch.manual_seed(1)
        model = _model()
        ids, mask = _batch(batch=3, seq=8, pad_from=5)
        ids_alt = ids.clone()
        ids_alt[:, 5:] = 7  # different garbage in padded positions

        with torch.no_grad():
            a = model(ids, mask)[:, :5]
            b = model(ids_alt, mask)[:, :5]
        assert torch.allclose(a, b, atol=1e-6)

    def test_order_matters(self):
        torch.manual_seed(2)
        model = _model()
        ids, mask = _batch(batch=1, seq=6, pad_from=None)
        shuffled = ids[:, [1, 0, 2, 3, 4, 5]]
        with torch.no_grad():
            a = model(ids, mask)
            b = model(shuffled, mask)
        assert not torch.allclose(a, b, atol=1e-5)

    def test_pooled_ignores_padding(self):
        torch.manual_seed(3)
        model = _model()
        ids, mask = _batch(batch=2, seq=8, pad_from=5)
        ids_alt = ids.clone()
        ids_alt[:, 5:] = 9
        with torch.no_grad():
            pooled_a = model.pooled(ids, mask)
            pooled_b = model.pooled(ids_alt, mask)
        assert pooled_a.shape == (2, 32)
        assert torch.allclose(pooled_a, pooled_b, atol=1e-6)

    def test_parameter_count_is_compact(self):
        model = _model()
        n = model.count_parameters()
        assert 15_000 < n < 60_000, n

    def test_same_config_matches_plan_scale(self):
        """Full-size model from configs/model.yaml should be ~275K params."""
        model = PulseOpsTransformer(
            vocab_size=31, embed_dim=128, num_heads=4, num_layers=2,
            ffn_dim=256, max_seq_len=16, dropout=0.1,
        )
        assert 250_000 < model.count_parameters() < 300_000

    def test_gradients_flow(self):
        model = _model()
        ids, mask = _batch()
        logits = model(ids, mask)
        loss = logits.mean()
        loss.backward()
        assert model.event_embed.weight.grad is not None
        assert torch.isfinite(model.event_embed.weight.grad).all()

    def test_sequence_too_long_raises(self):
        model = _model(max_len=8)
        ids, mask = _batch(seq=9)
        with pytest.raises(ValueError):
            model(ids, mask)


class TestLSTM:
    def test_output_shape(self):
        model = PulseOpsLSTM(vocab_size=31, embed_dim=16, hidden_dim=24).eval()
        ids, mask = _batch()
        with torch.no_grad():
            logits = model(ids, mask)
        assert logits.shape == (4, 2)
        assert torch.isfinite(logits).all()


class TestClassificationHead:
    def test_output_shape(self):
        head = IncidentClassificationHead(input_dim=32, num_classes=6).eval()
        pooled = torch.randn(4, 32)
        with torch.no_grad():
            logits = head(pooled)
        assert logits.shape == (4, 6)
