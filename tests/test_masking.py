"""Tests for masked-event masking (training + scoring modes)."""
import pytest

torch = pytest.importorskip("torch")

from src.training.masking import IGNORE_INDEX, mask_all_real, random_event_mask


def _batch():
    ids = torch.tensor([[5, 6, 7, 0, 0], [8, 9, 0, 0, 0], [3, 4, 5, 6, 7]])
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0], [1, 1, 1, 1, 1]])
    return ids, mask


class TestRandomMasking:
    def test_padding_never_masked(self):
        ids, mask = _batch()
        masked, labels = random_event_mask(ids, mask, mask_id=31, ratio=0.5, generator=torch.Generator().manual_seed(0))
        pad_positions = mask == 0
        assert (labels[pad_positions] == IGNORE_INDEX).all()
        assert (masked[pad_positions] == 0).all()

    def test_labels_only_at_masked_positions(self):
        ids, mask = _batch()
        masked, labels = random_event_mask(ids, mask, mask_id=31, ratio=0.5, generator=torch.Generator().manual_seed(0))
        chosen = labels != IGNORE_INDEX
        assert (masked[chosen] == 31).all()
        assert torch.equal(labels[chosen], ids[chosen])
        assert (labels[~chosen] == IGNORE_INDEX).all()

    def test_at_least_one_position_per_row(self):
        ids, mask = _batch()
        _, labels = random_event_mask(ids, mask, mask_id=31, ratio=0.01, generator=torch.Generator().manual_seed(0))
        per_row = (labels != IGNORE_INDEX).sum(dim=1)
        assert (per_row >= 1).all()

    def test_ratio_controls_count(self):
        ids, mask = _batch()
        _, labels = random_event_mask(ids, mask, mask_id=31, ratio=0.5, generator=torch.Generator().manual_seed(0))
        # rows with 3, 2, 5 real events => round(1.5)=2, round(1.0)=1, round(2.5)=2
        assert (labels != IGNORE_INDEX).sum(dim=1).tolist() == [2, 1, 2]

    def test_invalid_ratio(self):
        ids, mask = _batch()
        with pytest.raises(ValueError):
            random_event_mask(ids, mask, 31, ratio=0.0)
        with pytest.raises(ValueError):
            random_event_mask(ids, mask, 31, ratio=1.0)

    def test_original_batch_not_mutated(self):
        ids, mask = _batch()
        original = ids.clone()
        random_event_mask(ids, mask, 31, ratio=0.5, generator=torch.Generator().manual_seed(0))
        assert torch.equal(ids, original)


class TestScoringMask:
    def test_all_real_positions_masked(self):
        ids, mask = _batch()
        masked, true_ids = mask_all_real(ids, mask, mask_id=31)
        assert (masked[mask == 1] == 31).all()
        assert (masked[mask == 0] == 0).all()  # padding untouched
        assert torch.equal(true_ids, ids)
