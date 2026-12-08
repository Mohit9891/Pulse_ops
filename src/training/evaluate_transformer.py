"""Evaluate the trained Transformer as an unsupervised anomaly detector.

Pipeline:
    1. score validation windows (masked-event NLL) -> block-level max
    2. threshold = 99th percentile of validation-NORMAL block scores
    3. score test windows -> block-level max
    4. precision / recall / F1 / PR-AUC / ROC-AUC / confusion matrix
    5. compare against artifacts/metrics/baselines.json

Test labels are used ONLY for the final metrics, never for calibration.

Run:
    python -m src.training.evaluate_transformer
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.features.dataset import PulseOpsWindowDataset
from src.inference.scoring import (
    aggregate_to_blocks,
    calibrate_threshold,
    detect,
    load_transformer_checkpoint,
    score_dataset,
)
from src.models.baseline import evaluate_scores
from src.utils.config import load_config, project_path
from src.utils.seed import set_seed


def _describe(scores: np.ndarray) -> dict:
    return {
        "n": int(len(scores)),
        "mean": round(float(np.mean(scores)), 4),
        "median": round(float(np.median(scores)), 4),
        "p95": round(float(np.percentile(scores, 95)), 4),
        "p99": round(float(np.percentile(scores, 99)), 4),
        "max": round(float(np.max(scores)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="artifacts/model/transformer_v1.pt")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    set_seed(42)
    data_cfg = load_config("data")
    train_cfg = load_config("training")
    processed = project_path(data_cfg["output"]["processed_dir"])
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    percentile = float(train_cfg["anomaly"]["threshold_percentile"])

    checkpoint_path = project_path(args.checkpoint)
    model, checkpoint = load_transformer_checkpoint(checkpoint_path, device)
    mask_id = int(checkpoint["mask_id"])
    print(f"checkpoint: {checkpoint_path} (epoch {checkpoint['epoch']}, "
          f"val loss {checkpoint['val_loss']})")
    print(f"device: {device}  params: {model.count_parameters():,}")

    arrays = dict(
        meta=processed / "windows_meta.parquet",
        ids=processed / "windows_ids.npy",
        masks=processed / "windows_masks.npy",
    )

    timings: dict[str, float] = {}

    # ---- validation: calibrate on normal blocks only ----
    t0 = time.perf_counter()
    val_ds = PulseOpsWindowDataset.from_arrays(**arrays, split="val")
    val_window_scores = score_dataset(model, val_ds, mask_id, args.batch_size, device)
    val_blocks = aggregate_to_blocks(val_ds.block_ids, val_window_scores, val_ds.labels)
    timings["val_scoring_seconds"] = round(time.perf_counter() - t0, 1)

    normal = val_blocks[val_blocks["label"] == 0]["score"].to_numpy()
    threshold = calibrate_threshold(normal, percentile)
    print(f"val windows: {len(val_window_scores):,}  blocks: {len(val_blocks):,}  "
          f"threshold (p{percentile:g} normal): {threshold:.4f}")

    # ---- test: score and evaluate ----
    t0 = time.perf_counter()
    test_ds = PulseOpsWindowDataset.from_arrays(**arrays, split="test")
    test_window_scores = score_dataset(model, test_ds, mask_id, args.batch_size, device)
    test_blocks = aggregate_to_blocks(test_ds.block_ids, test_window_scores, test_ds.labels)
    timings["test_scoring_seconds"] = round(time.perf_counter() - t0, 1)

    y_test = test_blocks["label"].to_numpy()
    test_scores = test_blocks["score"].to_numpy()
    test_metrics = evaluate_scores(y_test, test_scores, threshold)
    window_metrics = evaluate_scores(test_ds.labels, test_window_scores, threshold)

    print(f"test blocks: {test_metrics['n']:,}  anomalies: {test_metrics['n_positive']:,}")
    print(f"test F1={test_metrics['f1']}  PR-AUC={test_metrics['pr_auc']}  "
          f"ROC-AUC={test_metrics['roc_auc']}")

    # ---- baseline comparison ----
    baseline_path = project_path("artifacts/metrics/baselines.json")
    comparison = {}
    if baseline_path.exists():
        baselines = json.load(open(baseline_path, encoding="utf-8"))
        for entry in baselines.get("baselines", []):
            comparison[entry["model"]] = {
                "f1": entry["test"]["f1"],
                "pr_auc": entry["test"]["pr_auc"],
                "roc_auc": entry["test"]["roc_auc"],
                "delta_f1": round(test_metrics["f1"] - entry["test"]["f1"], 4),
                "delta_pr_auc": round(test_metrics["pr_auc"] - entry["test"]["pr_auc"], 4),
            }

    result = {
        "dataset": "HDFS_v1",
        "model": "transformer_v1_masked_event",
        "checkpoint": str(checkpoint_path),
        "parameters": model.count_parameters(),
        "training": {
            "epoch": int(checkpoint["epoch"]),
            "val_loss": float(checkpoint["val_loss"]),
            "mask_ratio": float(checkpoint["mask_ratio"]),
            "seed": int(checkpoint["seed"]),
        },
        "threshold": threshold,
        "threshold_rule": f"p{percentile:g} of validation-NORMAL block scores",
        "val": {
            "n_windows": int(len(val_window_scores)),
            "n_blocks": int(len(val_blocks)),
            "n_normal_blocks": int(len(normal)),
            "normal_score_stats": _describe(normal),
        },
        "test": test_metrics,
        "test_window_level": window_metrics,
        "test_score_stats": {
            "normal": _describe(test_scores[y_test == 0]),
            "anomaly": _describe(test_scores[y_test == 1]),
        },
        "baselines_comparison": comparison,
        "timing": timings,
    }

    metrics_dir = project_path("artifacts/metrics")
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with open(metrics_dir / "transformer_eval.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    # per-block scores for the API / dashboard (Phase 4)
    test_blocks.to_parquet(metrics_dir / "transformer_test_blocks.parquet", index=False)
    val_blocks.to_parquet(metrics_dir / "transformer_val_blocks.parquet", index=False)

    threshold_path = project_path("artifacts/model/anomaly_threshold.json")
    threshold_path.parent.mkdir(parents=True, exist_ok=True)
    with open(threshold_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "threshold": threshold,
                "percentile": percentile,
                "rule": f"p{percentile:g} of validation-NORMAL block scores",
                "aggregation": "max over windows per block",
                "checkpoint": str(checkpoint_path),
            },
            f,
            indent=2,
        )

    print(f"metrics saved to {metrics_dir / 'transformer_eval.json'}")
    print(f"threshold saved to {threshold_path}")


if __name__ == "__main__":
    main()
