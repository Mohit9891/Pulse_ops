"""Phase 1 orchestrator: build all data artifacts from configured inputs.

Run:
    python -m src.data.preprocess            (uses configs/data.yaml)

Produces (the Phase 1 artifact contract):
    data/processed/event_vocab.json
    data/processed/sequences.parquet
    data/processed/windows_ids.npy
    data/processed/windows_masks.npy
    data/processed/windows_meta.parquet
    data/processed/split.json
    artifacts/metrics/phase1_stats.json      (measured run statistics)
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from src.data import load_data
from src.features.event_mapping import EventVocab
from src.features.sequence_builder import (
    assign_windows,
    build_window_arrays,
    save_split,
    split_by_block,
)
from src.utils.config import load_config, project_path
from src.utils.seed import set_seed

METRIC_KEYS = ("mean", "median", "p95", "p99", "max")


def _length_stats(values) -> dict:
    lengths = pd.Series(values)
    return {
        "mean": round(float(lengths.mean()), 2),
        "median": float(lengths.median()),
        "p95": float(lengths.quantile(0.95)),
        "p99": float(lengths.quantile(0.99)),
        "max": int(lengths.max()),
    }


def build_artifacts(config: dict | None = None) -> dict:
    """Run the full Phase 1 pipeline. Returns the stats dict."""
    cfg = config or load_config("data")
    use_sample = bool(cfg["dataset"].get("use_sample", False))
    window_size = int(cfg["window"]["size"])
    stride = int(cfg["window"]["stride"])
    seed = int(cfg["split"]["seed"])
    ratios = (float(cfg["split"]["train"]), float(cfg["split"]["val"]), float(cfg["split"]["test"]))
    processed_dir = project_path(cfg["output"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)

    t0 = time.perf_counter()
    stats: dict = {"window_size": window_size, "stride": stride, "seed": seed, "split_ratios": ratios}

    # ---- 1. load sessions -------------------------------------------------
    if use_sample:
        df = load_data.load_structured_csv(project_path(cfg["dataset"]["structured_csv"]))
        sessions = load_data.sessions_from_structured(df)
        sessions["label"] = 0  # HDFS_2k has no block labels; dev sample is unlabeled
        stats["source"] = f"sample:{cfg['dataset']['structured_csv']}"
        stats["skipped_rows"] = int(sessions.attrs.get("skipped_rows", 0))
    else:
        sessions = load_data.load_event_traces(project_path(cfg["dataset"]["event_traces"]))
        labels = load_data.load_anomaly_labels(project_path(cfg["dataset"]["anomaly_labels"]))
        stats["source"] = "full:HDFS_v1/Event_traces.csv"
        if sessions["block_id"].duplicated().any():
            raise ValueError("duplicate block ids in Event_traces.csv")
        if labels["block_id"].duplicated().any():
            raise ValueError("duplicate block ids in anomaly_label.csv")
        missing_labels = set(sessions["block_id"]) - set(labels["block_id"])
        if missing_labels:
            raise ValueError(
                f"{len(missing_labels)} sessions have no anomaly label "
                f"(e.g. {sorted(missing_labels)[:3]})"
            )
        sessions = sessions.merge(labels, on="block_id", how="left", validate="one_to_one")

    stats["sessions"] = int(len(sessions))
    stats["session_length"] = _length_stats(sessions["events"].map(len).tolist())

    # ---- 2. vocabulary ----------------------------------------------------
    vocab = EventVocab(
        pad_token=cfg["vocab"]["pad_token"],
        unk_token=cfg["vocab"]["unk_token"],
        pad_id=int(cfg["vocab"]["pad_id"]),
    )
    for events in sessions["events"]:
        for event in events:
            vocab.add(event)
    vocab.ensure_mask()  # reserved for masked-event training (Phase 3)
    vocab.save(processed_dir / "event_vocab.json")
    stats["vocab_size"] = vocab.size
    stats["vocab_events"] = vocab.size - 3  # exclude <PAD>/<UNK>/<MASK>

    # ---- 3. labels / imbalance -------------------------------------------
    if not use_sample:
        stats["anomaly_sessions"] = int(sessions["label"].sum())
        stats["anomaly_ratio"] = round(float(sessions["label"].mean()), 5)
        n_normal = int((sessions["label"] == 0).sum())
        n_anom = int((sessions["label"] == 1).sum())
        stats["imbalance_ratio"] = round(n_normal / max(n_anom, 1), 2)
        stats["always_normal_accuracy"] = round(n_normal / len(sessions), 5)

    # ---- 4. leak-proof block-level split (BEFORE windows) ------------------
    split = split_by_block(sessions, ratios=ratios, seed=seed)
    save_split(split, processed_dir / "split.json")
    stats["split_blocks"] = {name: len(blocks) for name, blocks in split.items()}

    # ---- 5. windows (dense arrays) + split assignment ----------------------
    ids, masks, meta = build_window_arrays(sessions, vocab, window_size=window_size, stride=stride)
    meta = assign_windows(meta, split)
    np.save(processed_dir / "windows_ids.npy", ids)
    np.save(processed_dir / "windows_masks.npy", masks)
    meta.to_parquet(processed_dir / "windows_meta.parquet", index=False)

    sequences_out = sessions[["block_id", "events", "label"]]
    sequences_out.to_parquet(processed_dir / "sequences.parquet", index=False)

    stats["windows"] = int(len(meta))
    stats["windows_by_split"] = {k: int(v) for k, v in meta["split"].value_counts().items()}
    stats["padding_share"] = round(float(1.0 - masks.mean()), 4)
    if not use_sample:
        stats["anomaly_windows"] = int(meta["label"].sum())
        stats["anomaly_window_ratio"] = round(float(meta["label"].mean()), 5)

    stats["elapsed_seconds"] = round(time.perf_counter() - t0, 2)

    # ---- 6. persist run stats (Section 20: every run is recorded) ---------
    metrics_dir = project_path(cfg["output"]["artifacts_dir"], "metrics")
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with open(metrics_dir / "phase1_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Phase 1 data artifacts")
    parser.add_argument("--config", default="data", help="config name in configs/")
    args = parser.parse_args()
    stats = build_artifacts(load_config(args.config))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
