"""Train + evaluate the Phase 2 baselines on the leak-proof block split.

Run:
    python -m src.training.train_baseline

Outputs:
    artifacts/model/isolation_forest.joblib
    artifacts/model/tfidf_logreg.joblib
    artifacts/metrics/baselines.json
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from src.features.event_mapping import EventVocab
from src.features.sequence_builder import load_split
from src.models.baseline import (
    build_count_matrix,
    build_tfidf_text,
    evaluate_predictions,
    evaluate_scores,
)
from src.utils.config import load_config, project_path
from src.utils.seed import set_seed


def _split_masks(sequences: pd.DataFrame, split: dict[str, set[str]]) -> dict[str, np.ndarray]:
    assigned = sequences["block_id"].map(
        {b: name for name, blocks in split.items() for b in blocks}
    )
    if assigned.isna().any():
        raise ValueError("some sequences are missing from split.json")
    return {name: (assigned == name).to_numpy() for name in ("train", "val", "test")}


def train_isolation_forest(X, y, masks, seed: int = 42) -> dict:
    """Unsupervised baseline: fit on NORMAL train sessions only.

    Features are L1-normalized event frequencies: raw counts are dominated by
    session length, and Isolation Forest then mostly isolates *long* sessions
    rather than unusual *patterns* (measured: PR-AUC 0.06 raw vs 0.85
    normalized). ``max_samples=1.0`` uses all normal training sessions;
    the default 256 subsample was too small for a 400K-session corpus.
    """
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import normalize

    t0 = time.perf_counter()
    Xn = normalize(X)  # row-wise L1: relative event frequencies

    model = IsolationForest(
        n_estimators=200,
        max_samples=1.0,
        contamination="auto",
        random_state=seed,
        n_jobs=-1,
    )
    normal_train = masks["train"] & (y == 0)
    model.fit(Xn[normal_train])

    # higher = more anomalous
    scores_val = -model.score_samples(Xn[masks["val"]])
    scores_test = -model.score_samples(Xn[masks["test"]])
    y_val, y_test = y[masks["val"]], y[masks["test"]]

    # threshold from VALIDATION-NORMAL scores only (plan Section 9.3)
    threshold = float(np.percentile(scores_val[y_val == 0], 99.0))

    result = {
        "model": "isolation_forest",
        "features": f"L1-normalized event frequencies ({X.shape[1]} dims)",
        "trained_on": f"{int(normal_train.sum())} normal training sessions",
        "threshold_rule": "99th percentile of validation-normal anomaly scores",
        "val": evaluate_scores(y_val, scores_val, threshold),
        "test": evaluate_scores(y_test, scores_test, threshold),
        "train_seconds": round(time.perf_counter() - t0, 1),
    }
    return {"model": model, "result": result}


def train_tfidf_logreg(texts, y, masks, seed: int = 42) -> dict:
    """Supervised baseline: TF-IDF (events + bigrams) + class-balanced LR."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    t0 = time.perf_counter()
    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    token_pattern=r"\S+",
                    ngram_range=(1, 2),
                    min_df=5,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    C=1.0,
                    random_state=seed,
                ),
            ),
        ]
    )
    pipeline.fit([texts[i] for i in np.where(masks["train"])[0]], y[masks["train"]])

    probs_val = pipeline.predict_proba([texts[i] for i in np.where(masks["val"])[0]])[:, 1]
    probs_test = pipeline.predict_proba([texts[i] for i in np.where(masks["test"])[0]])[:, 1]

    result = {
        "model": "tfidf_logreg",
        "features": "TF-IDF of event ids (1-2 grams), class_weight=balanced",
        "val": evaluate_predictions(y[masks["val"]], probs_val),
        "test": evaluate_predictions(y[masks["test"]], probs_test),
        "n_features": int(len(pipeline.named_steps["tfidf"].vocabulary_)),
        "train_seconds": round(time.perf_counter() - t0, 1),
    }
    return {"model": pipeline, "result": result}


def main() -> None:
    cfg = load_config("data")
    set_seed(42)
    processed = project_path(cfg["output"]["processed_dir"])
    sequences = pd.read_parquet(processed / "sequences.parquet")
    split = load_split(processed / "split.json")
    vocab = EventVocab.load(processed / "event_vocab.json")

    masks = _split_masks(sequences, split)
    y = sequences["label"].to_numpy()
    events = sequences["events"].tolist()

    print(f"sessions: {len(sequences):,}  train/val/test: "
          f"{masks['train'].sum():,}/{masks['val'].sum():,}/{masks['test'].sum():,}")

    X = build_count_matrix(events, vocab)
    print(f"count matrix: {X.shape}, positives in train: {int(y[masks['train']].sum()):,}")

    iso = train_isolation_forest(X, y, masks)
    print(f"isolation forest: test F1={iso['result']['test']['f1']}, "
          f"PR-AUC={iso['result']['test']['pr_auc']} ({iso['result']['train_seconds']}s)")

    texts = [build_tfidf_text(session) for session in events]
    lr = train_tfidf_logreg(texts, y, masks)
    print(f"tfidf+logreg: test F1={lr['result']['test']['f1']}, "
          f"PR-AUC={lr['result']['test']['pr_auc']} ({lr['result']['train_seconds']}s)")

    metrics = {
        "dataset": "HDFS_v1",
        "split": "block-level 70/15/15, seed 42",
        "split_sizes": {name: int(mask.sum()) for name, mask in masks.items()},
        "baselines": [iso["result"], lr["result"]],
    }
    metrics_dir = project_path(cfg["output"]["artifacts_dir"], "metrics")
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with open(metrics_dir / "baselines.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    model_dir = project_path(cfg["output"]["artifacts_dir"], "model")
    model_dir.mkdir(parents=True, exist_ok=True)
    import joblib

    joblib.dump(iso["model"], model_dir / "isolation_forest.joblib")
    joblib.dump(lr["model"], model_dir / "tfidf_logreg.joblib")
    print(f"metrics saved to {metrics_dir / 'baselines.json'}")


if __name__ == "__main__":
    main()
