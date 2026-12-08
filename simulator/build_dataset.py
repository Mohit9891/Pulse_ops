"""Build the synthetic incident dataset artifacts (vocab, arrays, split, stats).

Run:
    python -m simulator.build_dataset
    python -m simulator.build_dataset --n-per-fault 500 --out-dir data/synthetic_small

Outputs (default ``data/synthetic``):
    incidents.parquet        incident_id, fault_type, root_cause_service, events, split
    sequences_ids.npy        int32 [n_incidents, max_len]
    sequences_masks.npy      int8  [n_incidents, max_len]
    sequences_meta.parquet   window_id, block_id, label, split, incident_id, ...
    synthetic_vocab.json     EventVocab (PAD/UNK/events)
    split.json               incident ids per split
    stats.json               class names, counts, timings
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from simulator.generator import generate_incidents
from simulator.scenarios import FAULT_NAMES, event_token  # noqa: F401 (documents token format)
from src.features.event_mapping import EventVocab
from src.features.sequence_builder import save_split, split_by_block
from src.utils.config import project_path


def build(
    out_dir: str = "data/synthetic",
    n_per_fault: int = 1200,
    seed: int = 42,
    max_len: int = 48,
) -> dict:
    t0 = time.perf_counter()
    incidents = generate_incidents(n_per_fault=n_per_fault, seed=seed)

    fault_to_id = {name: i for i, name in enumerate(FAULT_NAMES)}
    incidents["label"] = incidents["fault_type"].map(fault_to_id)
    if incidents["label"].isna().any():
        raise ValueError("unknown fault type in generated incidents")

    # ---- vocabulary ----
    vocab = EventVocab()
    for events in incidents["events"]:
        for token in events:
            vocab.add(token)

    # ---- dense arrays ----
    n = len(incidents)
    ids = np.full((n, max_len), vocab.pad_id, dtype=np.int32)
    masks = np.zeros((n, max_len), dtype=np.int8)
    truncated = 0
    for i, events in enumerate(incidents["events"]):
        encoded = vocab.encode(list(events))
        if len(encoded) > max_len:
            truncated += 1
            encoded = encoded[:max_len]
        ids[i, : len(encoded)] = encoded
        masks[i, : len(encoded)] = 1

    # ---- leak-proof split by incident, stratified by fault type ----
    split_frame = pd.DataFrame(
        {"block_id": incidents["incident_id"], "label": incidents["label"]}
    )
    split = split_by_block(split_frame, ratios=(0.70, 0.15, 0.15), seed=seed)
    block_to_split = {b: name for name, blocks in split.items() for b in blocks}
    incidents["split"] = incidents["incident_id"].map(block_to_split)

    meta = pd.DataFrame(
        {
            "window_id": np.arange(n, dtype=np.int64),
            "block_id": incidents["incident_id"].to_numpy(),
            "label": incidents["label"].to_numpy(dtype=np.int64),
            "split": incidents["split"].to_numpy(),
            "incident_id": incidents["incident_id"].to_numpy(),
            "fault_type": incidents["fault_type"].to_numpy(),
            "root_cause_service": incidents["root_cause_service"].to_numpy(),
            "n_events": incidents["n_events"].to_numpy(),
            "truncated": np.where(
                incidents["n_events"] > max_len, 1, 0
            ).astype(np.int8),
        }
    )

    out = project_path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    incidents.to_parquet(out / "incidents.parquet", index=False)
    np.save(out / "sequences_ids.npy", ids)
    np.save(out / "sequences_masks.npy", masks)
    meta.to_parquet(out / "sequences_meta.parquet", index=False)
    vocab.save(out / "synthetic_vocab.json")
    save_split(split, out / "split.json")

    split_counts = {name: int((meta["split"] == name).sum()) for name in split}
    split_class_counts = {
        name: meta.loc[meta["split"] == name, "label"].value_counts().sort_index().tolist()
        for name in split
    }
    stats = {
        "n_incidents": int(n),
        "n_per_fault": int(n_per_fault),
        "fault_names": list(FAULT_NAMES),
        "class_counts": meta["label"].value_counts().sort_index().tolist(),
        "split_sizes": split_counts,
        "split_class_counts": split_class_counts,
        "vocab_size": vocab.size,
        "max_len": int(max_len),
        "mean_events": round(float(meta["n_events"].mean()), 2),
        "max_events": int(meta["n_events"].max()),
        "truncated_incidents": int(truncated),
        "seed": int(seed),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    with open(out / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="data/synthetic")
    parser.add_argument("--n-per-fault", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-len", type=int, default=48)
    args = parser.parse_args()
    stats = build(args.out_dir, args.n_per_fault, args.seed, args.max_len)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
