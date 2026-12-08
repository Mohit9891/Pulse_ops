"""Tests for the event vocabulary (train/inference parity artifact)."""
from src.features.event_mapping import EventVocab


class TestVocabBasics:
    def test_pad_and_unk_reserved(self):
        vocab = EventVocab()
        assert vocab.encode(["<PAD>"]) == [0]
        assert vocab.encode(["<UNK>"]) == [1]
        assert vocab.encode(["anything", "<PAD>"]) == [1, 0]  # unknowns fall to <UNK>=1

    def test_events_start_at_2(self):
        vocab = EventVocab()
        assert vocab.add("E5") == 2
        assert vocab.add("E11") == 3
        assert vocab.add("E5") == 2  # idempotent

    def test_encode_unknown_never_crashes(self):
        vocab = EventVocab()
        vocab.add("E1")
        assert vocab.encode(["E1", "EXYZ", "E1"]) == [2, 1, 2]

    def test_round_trip(self):
        vocab = EventVocab()
        for t in ["E5", "E11", "E16"]:
            vocab.add(t)
        tokens = ["E5", "E11", "E16", "E5"]
        ids = vocab.encode(tokens)
        assert vocab.decode(ids) == tokens

    def test_mask_token_appended_without_shifting_events(self):
        vocab = EventVocab()
        for t in ("E1", "E2"):
            vocab.add(t)
        before = vocab.encode(["E1", "E2"])
        mask_id = vocab.ensure_mask()
        assert vocab.encode(["E1", "E2"]) == before  # event ids unchanged
        assert mask_id not in before
        assert vocab.ensure_mask() == mask_id  # idempotent
        assert vocab.decode([mask_id]) == ["<MASK>"]


class TestVocabPersistence:
    def test_save_load_round_trip(self, tmp_path):
        vocab = EventVocab()
        for t in ["E1", "E2", "E3"]:
            vocab.add(t)
        vocab.ensure_mask()
        path = tmp_path / "event_vocab.json"
        vocab.save(path)

        loaded = EventVocab.load(path)
        tokens = ["E1", "E2", "E3", "E1"]
        assert loaded.encode(tokens) == vocab.encode(tokens)
        assert loaded.decode(vocab.encode(tokens)) == tokens
        assert loaded.size == vocab.size
        assert loaded.mask_id == vocab.mask_id
