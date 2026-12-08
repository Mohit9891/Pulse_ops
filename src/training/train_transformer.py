"""Train the Transformer with masked-event prediction on NORMAL windows only.

Run:
    python -m src.training.train_transformer                 # full run
    python -m src.training.train_transformer --max-batches 50  # smoke test

Outputs:
    artifacts/model/transformer_v1.pt
    artifacts/metrics/transformer_training.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from src.features.dataset import PulseOpsWindowDataset
from src.features.event_mapping import EventVocab
from src.models.transformer import PulseOpsTransformer
from src.training.masking import random_event_mask
from src.utils.config import load_config, project_path
from src.utils.seed import set_seed


def _normal_subset(dataset: PulseOpsWindowDataset) -> Subset:
    idx = np.where(dataset.labels == 0)[0]
    if len(idx) == 0:
        raise ValueError("no normal windows available for training/validation")
    return Subset(dataset, idx.tolist())


def _limit(dataset, n: int | None, seed: int):
    """Deterministic random subset so epochs stay bounded on CPU."""
    if not n or len(dataset) <= n:
        return dataset
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(dataset), size=n, replace=False)
    return Subset(dataset, idx.tolist())


def masked_loss(model, batch, mask_id: int, ratio: float, generator=None, device=None) -> torch.Tensor:
    """Mask events on CPU, then move only the masked batch to the model device.

    Masking row-by-row on a CUDA tensor would force one GPU->CPU sync per row.
    DataLoader batches are CPU tensors, so we mask there and transfer after.
    """
    target = device or next(model.parameters()).device
    masked_ids, labels = random_event_mask(
        batch["event_ids"], batch["mask"], mask_id, ratio, generator
    )
    mask = batch["mask"].to(target)
    logits = model(masked_ids.to(target), mask)
    return F.cross_entropy(
        logits.view(-1, logits.size(-1)), labels.to(target).view(-1), ignore_index=-100
    )


@torch.no_grad()
def evaluate_loss(
    model, loader, mask_id: int, ratio: float, max_batches: int | None = None, device=None
) -> float:
    model.eval()
    total, count = 0.0, 0
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        loss = masked_loss(model, batch, mask_id, ratio, device=device)
        total += float(loss)
        count += 1
    return total / max(1, count)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max-batches", type=int, default=None, help="limit batches (smoke)")
    parser.add_argument("--limit-train", type=int, default=None, help="limit train windows")
    parser.add_argument("--train-windows", type=int, default=200_000,
                        help="random subset of normal train windows per run")
    parser.add_argument("--val-windows", type=int, default=20_000)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    data_cfg = load_config("data")
    model_cfg = load_config("model")["model"]
    train_cfg = load_config("training")["training"]

    processed = project_path(data_cfg["output"]["processed_dir"])
    vocab = EventVocab.load(processed / "event_vocab.json")
    mask_id = vocab.ensure_mask()
    model_cfg["vocab_size"] = vocab.size
    model_cfg["pad_id"] = vocab.pad_id

    epochs = args.epochs or int(train_cfg["epochs"])
    batch_size = args.batch_size or int(train_cfg["batch_size"])
    lr = args.lr or float(train_cfg["lr"])
    ratio = float(train_cfg["mask_ratio"])
    patience = int(train_cfg["early_stopping_patience"])
    seed = int(train_cfg["seed"])
    set_seed(seed)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    arrays = dict(
        meta=processed / "windows_meta.parquet",
        ids=processed / "windows_ids.npy",
        masks=processed / "windows_masks.npy",
    )
    train_ds = _normal_subset(PulseOpsWindowDataset.from_arrays(**arrays, split="train"))
    val_ds = _normal_subset(PulseOpsWindowDataset.from_arrays(**arrays, split="val"))
    train_ds = _limit(train_ds, args.train_windows, seed)
    val_ds = _limit(val_ds, args.val_windows, seed + 1)
    if args.limit_train:
        train_ds = Subset(train_ds, list(range(min(args.limit_train, len(train_ds)))))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    print(f"device: {device}  train windows: {len(train_ds):,}  val windows: {len(val_ds):,}")
    print(f"vocab: {vocab.size}  mask_id: {mask_id}  params: "
          f"{PulseOpsTransformer(**model_cfg).count_parameters():,}")

    model = PulseOpsTransformer(**model_cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=float(train_cfg["weight_decay"])
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    generator = torch.Generator().manual_seed(seed)

    history = {"config": model_cfg, "epochs": epochs, "batch_size": batch_size,
               "lr": lr, "mask_ratio": ratio, "seed": seed, "epoch_losses": []}
    best_val = float("inf")
    best_epoch = -1
    stale = 0
    model_dir = project_path("artifacts/model")
    model_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.perf_counter()
        running, steps = 0.0, 0
        for i, batch in enumerate(train_loader):
            if args.max_batches is not None and i >= args.max_batches:
                break
            loss = masked_loss(model, batch, mask_id, ratio, generator, device=device)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += float(loss.detach())
            steps += 1
        train_loss = running / max(1, steps)
        val_loss = evaluate_loss(model, val_loader, mask_id, ratio, args.max_batches, device=device)
        elapsed = time.perf_counter() - t0
        scheduler.step()

        print(f"epoch {epoch:02d}/{epochs}  train {train_loss:.4f}  val {val_loss:.4f}  "
              f"({elapsed:.0f}s)")
        history["epoch_losses"].append(
            {"epoch": epoch, "train": round(train_loss, 4), "val": round(val_loss, 4),
             "seconds": round(elapsed, 1)}
        )

        if val_loss < best_val - 1e-5:
            best_val, best_epoch, stale = val_loss, epoch, 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": model_cfg,
                    "vocab_size": vocab.size,
                    "mask_id": mask_id,
                    "pad_id": vocab.pad_id,
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "mask_ratio": ratio,
                    "seed": seed,
                    "version": "v1",
                },
                model_dir / "transformer_v1.pt",
            )
            print(f"  saved checkpoint (val {val_loss:.4f})")
        else:
            stale += 1
            if stale >= patience:
                print(f"early stopping at epoch {epoch} (best epoch {best_epoch})")
                break

    history["best_val_loss"] = round(best_val, 4)
    history["best_epoch"] = best_epoch
    metrics_dir = project_path("artifacts/metrics")
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with open(metrics_dir / "transformer_training.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"done. best val loss {best_val:.4f} at epoch {best_epoch}")


if __name__ == "__main__":
    main()
