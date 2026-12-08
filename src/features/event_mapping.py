"""Event vocabulary: template/event-id strings <-> integer ids.

Rules (locked in Phase 1, used by everything downstream):
- id 0 is reserved for <PAD>
- real events start at 1, assigned in stable first-seen order
- the vocabulary is a saved artifact (event_vocab.json); inference must load
  it, never re-derive it (train/inference parity, plan Section 20)
"""
from __future__ import annotations

import json
from pathlib import Path


class EventVocab:
    """Bidirectional mapping between event-id strings and integers.

    Special tokens: <PAD> = 0, <UNK> = 1. Event ids start at 2. The <MASK>
    token is appended on demand (id = size before adding) so existing event
    ids never shift; it is required by the masked-event training objective.
    """

    MASK_TOKEN = "<MASK>"

    def __init__(self, pad_token: str = "<PAD>", unk_token: str = "<UNK>", pad_id: int = 0):
        self.pad_token = pad_token
        self.unk_token = unk_token
        self.pad_id = pad_id
        self.unk_id = pad_id + 1
        self.mask_id: int | None = None
        # token -> int; special tokens occupy 0 (<PAD>) and 1 (<UNK>)
        self._token_to_id: dict[str, int] = {pad_token: pad_id, unk_token: self.unk_id}
        self._id_to_token: dict[int, str] = {pad_id: pad_token, self.unk_id: unk_token}

    @property
    def size(self) -> int:
        return len(self._token_to_id)

    def ensure_mask(self) -> int:
        """Register <MASK> (idempotent) and return its id."""
        if self.mask_id is None:
            self.mask_id = self.add(self.MASK_TOKEN)
        return self.mask_id

    def add(self, token: str) -> int:
        """Register a new event token; no-op if already present."""
        if token not in self._token_to_id:
            idx = len(self._token_to_id)
            self._token_to_id[token] = idx
            self._id_to_token[idx] = token
        return self._token_to_id[token]

    def encode(self, tokens: list[str]) -> list[int]:
        """Map event tokens to ints; unknown tokens map to <UNK> (never crash)."""
        return [self._token_to_id.get(t, self.unk_id) for t in tokens]

    def decode(self, ids: list[int]) -> list[str]:
        """Map ints back to event tokens (inverse of encode)."""
        return [self._id_to_token.get(i, self.unk_token) for i in ids]

    def encode_events(self, events: list[str]) -> list[int]:
        """Encode a full event sequence, padding/unknown handling left to caller."""
        return self.encode(events)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pad_token": self.pad_token,
            "unk_token": self.unk_token,
            "pad_id": self.pad_id,
            "mask_id": self.mask_id,
            "token_to_id": self._token_to_id,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "EventVocab":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        vocab = cls(
            pad_token=payload["pad_token"],
            unk_token=payload["unk_token"],
            pad_id=payload["pad_id"],
        )
        vocab._token_to_id = dict(payload["token_to_id"])
        vocab._id_to_token = {i: t for t, i in vocab._token_to_id.items()}
        vocab.mask_id = payload.get("mask_id")
        return vocab
