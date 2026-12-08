"""Train and evaluate the incident-type classifier on synthetic incidents.

Run:
    python -m src.training.train_incident_classifier

Inputs:
    data/synthetic/sequences_ids.npy, sequences_masks.npy, sequences_meta.parquet,
    synthetic_vocab.json, stats.json

Outputs:
    artifacts/model/incident_classifier.pt
    artifacts/metrics/incident_classification.json
    artifacts/metrics/incident_test_predictions.parquet
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.features.dataset import PulseOpsWindowDataset
from src.features.event_mapping import EventVocab
from src.models.incident_classifier import IncidentClassifier
from src.utils.config import project_path
from src.utils.seed import set_seed


def _class_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> dict:
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_recall_fscore_support,
    )

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(class_names))), zero_division=0
    )
    per_class = {
        name: {
            "precision": round(float(precision[i]), 4),
            "recall": round(float(recall[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(support[i]),
        }
        for i, name in enumerate(class_names)
    }
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted")), 4),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=list(range(len(class_names)))
        ).tolist(),
        "n": int(len(y_true)),
    }


@torch.no_grad()
def evaluate(model, loader, device) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss, count = 0.0, 0
    probs, labels = [], []
    for batch in loader:
        ids = batch["event_ids"].to(device)
        mask = batch["mask"].to(device)
        y = batch["label"].to(device)
        logits = model(ids, mask)
        total_loss += float(F.cross_entropy(logits, y))
        count += 1
        probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
        labels.append(y.cpu().numpy())
    return total_loss / max(1, count), np.concatenate(probs), np.concatenate(labels)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/synthetic")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    set_seed(42)
    torch.set_num_threads(4)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    data_dir = project_path(args.data_dir)
    with open(data_dir / "stats.json", encoding="utf-8") as f:
        stats = json.load(f)
    class_names: list[str] = stats["fault_names"]
    num_classes = len(class_names)
    max_len = int(stats["max_len"])

    vocab = EventVocab.load(data_dir / "synthetic_vocab.json")
    arrays = dict(
        meta=data_dir / "sequences_meta.parquet",
        ids=data_dir / "sequences_ids.npy",
        masks=data_dir / "sequences_masks.npy",
    )
    train_ds = PulseOpsWindowDataset.from_arrays(**arrays, split="train")
    val_ds = PulseOpsWindowDataset.from_arrays(**arrays, split="val")
    test_ds = PulseOpsWindowDataset.from_arrays(**arrays, split="test")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    config = dict(
        vocab_size=vocab.size,
        num_classes=num_classes,
        embed_dim=64,
        num_heads=4,
        num_layers=2,
        ffn_dim=128,
        max_seq_len=max_len,
        dropout=0.1,
        pad_id=vocab.pad_id,
    )
    model = IncidentClassifier(**config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    print(f"device: {device}  params: {model.count_parameters():,}")
    print(f"incidents train/val/test: {len(train_ds):,}/{len(val_ds):,}/{len(test_ds):,}  "
          f"classes: {num_classes}  vocab: {vocab.size}")

    model_dir = project_path("artifacts/model")
    model_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = model_dir / "incident_classifier.pt"

    history = []
    best_f1 = -1.0
    best_epoch = -1
    stale = 0
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.perf_counter()
        running, steps = 0.0, 0
        for batch in train_loader:
            ids = batch["event_ids"].to(device)
            mask = batch["mask"].to(device)
            y = batch["label"].to(device)
            logits = model(ids, mask)
            loss = F.cross_entropy(logits, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += float(loss.detach())
            steps += 1
        train_loss = running / max(1, steps)

        val_loss, val_probs, val_labels = evaluate(model, val_loader, device)
        val_pred = val_probs.argmax(axis=1)
        val_metrics = _class_metrics(val_labels, val_pred, class_names)
        scheduler.step()
        elapsed = time.perf_counter() - t0

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "seconds": round(elapsed, 1),
            }
        )
        print(f"epoch {epoch:02d}/{args.epochs}  train {train_loss:.4f}  "
              f"val {val_loss:.4f}  val macro-F1 {val_metrics['macro_f1']:.4f}  "
              f"({elapsed:.1f}s)")

        if val_metrics["macro_f1"] > best_f1 + 1e-6:
            best_f1 = float(val_metrics["macro_f1"])
            best_epoch = epoch
            stale = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": config,
                    "class_names": class_names,
                    "max_len": max_len,
                    "vocab_size": vocab.size,
                    "pad_id": vocab.pad_id,
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "val_macro_f1": best_f1,
                    "seed": 42,
                },
                checkpoint_path,
            )
        else:
            stale += 1
            if stale >= args.patience:
                print(f"early stopping at epoch {epoch} (best epoch {best_epoch})")
                break

    # ---- test with the best checkpoint ----
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    test_loss, test_probs, test_labels = evaluate(model, test_loader, device)
    test_pred = test_probs.argmax(axis=1)
    test_metrics = _class_metrics(test_labels, test_pred, class_names)
    test_metrics["loss"] = round(test_loss, 4)

    print(f"test accuracy {test_metrics['accuracy']}  macro-F1 {test_metrics['macro_f1']}")

    # ---- artifacts ----
    test_meta = pd.read_parquet(data_dir / "sequences_meta.parquet")
    test_meta = test_meta[test_meta["split"] == "test"].reset_index(drop=True)
    if len(test_meta) != len(test_labels):
        raise ValueError("test metadata and predictions are misaligned")
    predictions = pd.DataFrame(
        {
            "incident_id": test_meta["incident_id"].to_numpy(),
            "fault_type": test_meta["fault_type"].to_numpy(),
            "root_cause_service": test_meta["root_cause_service"].to_numpy(),
            "label": test_labels,
            "predicted_label": test_pred,
            "predicted_fault": [class_names[i] for i in test_pred],
        }
    )
    for i, name in enumerate(class_names):
        predictions[f"prob_{name}"] = test_probs[:, i]

    metrics_dir = project_path("artifacts/metrics")
    metrics_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(metrics_dir / "incident_test_predictions.parquet", index=False)

    result = {
        "dataset": "synthetic microservices (5 services, 6 faults)",
        "model": "IncidentClassifier (Transformer encoder + classification head)",
        "parameters": model.count_parameters(),
        "config": config,
        "class_names": class_names,
        "dataset_stats": {
            "n_train": len(train_ds),
            "n_val": len(val_ds),
            "n_test": len(test_ds),
            "vocab_size": vocab.size,
            "max_len": max_len,
        },
        "training": {
            "epochs_requested": args.epochs,
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_f1,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "early_stopping_patience": args.patience,
            "total_seconds": round(time.perf_counter() - t_start, 1),
            "history": history,
        },
        "test": test_metrics,
    }
    with open(metrics_dir / "incident_classification.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"saved {checkpoint_path} and {metrics_dir / 'incident_classification.json'}")


if __name__ == "__main__":
    main()
