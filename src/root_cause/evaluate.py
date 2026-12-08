"""Evaluate root-cause ranking on the synthetic incident test split.

Reports Top-1, Top-3, and MRR under three settings:

    oracle_fault     : true incident type is given (rank quality of evidence)
    predicted_fault  : incident classifier output is used end-to-end
    prior_only       : fault-type prior only (ablation without event evidence)

Run:
    python -m src.root_cause.evaluate
"""
from __future__ import annotations

import json

import pandas as pd

from simulator.scenarios import DEPENDENCIES, PROPAGATION_TEMPLATES
from src.root_cause.dependency_graph import DependencyGraph
from src.root_cause.ranker import (
    RootCauseRanker,
    mean_reciprocal_rank,
    top_k_accuracy,
)
from src.utils.config import project_path


def _metrics(rankings: list[list[dict]], truth: list[str]) -> dict:
    return {
        "top1": round(top_k_accuracy(rankings, truth, 1), 4),
        "top3": round(top_k_accuracy(rankings, truth, 3), 4),
        "mrr": round(mean_reciprocal_rank(rankings, truth), 4),
    }


def main() -> None:
    data_dir = project_path("data/synthetic")
    incidents = pd.read_parquet(data_dir / "incidents.parquet")
    predictions = pd.read_parquet(
        project_path("artifacts/metrics/incident_test_predictions.parquet")
    )

    train = incidents[incidents["split"] == "train"].reset_index(drop=True)
    test = incidents[incidents["split"] == "test"].reset_index(drop=True)
    if len(train) == 0 or len(test) == 0:
        raise ValueError("synthetic dataset has no train/test incidents")

    merged = test.merge(
        predictions[
            ["incident_id", "predicted_fault", "predicted_label"]
        ],
        on="incident_id",
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(test):
        raise ValueError(
            f"missing classifier predictions: {len(test) - len(merged)} test incidents"
        )

    graph = DependencyGraph(DEPENDENCIES)
    ranker = RootCauseRanker(
        graph, propagation_templates=set(PROPAGATION_TEMPLATES)
    ).fit(train)

    events = merged["events"].tolist()
    true_roots = merged["root_cause_service"].tolist()
    true_faults = merged["fault_type"].tolist()
    predicted_faults = merged["predicted_fault"].tolist()

    oracle_rankings = [ranker.rank(ev, ft) for ev, ft in zip(events, true_faults)]
    predicted_rankings = [ranker.rank(ev, ft) for ev, ft in zip(events, predicted_faults)]
    prior_rankings = [ranker.rank_prior_only(ft) for ft in true_faults]

    classification_accuracy = float(
        (merged["fault_type"] == merged["predicted_fault"]).mean()
    )

    result = {
        "dataset": "synthetic microservices (5 services, 6 faults)",
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "services": list(graph.services),
        "dependency_edges": {k: list(v) for k, v in DEPENDENCIES.items()},
        "ranker": {
            "weights": ranker.weights,
            "propagation_templates": sorted(PROPAGATION_TEMPLATES),
        },
        "incident_classifier_accuracy": round(classification_accuracy, 4),
        "metrics": {
            "oracle_fault": _metrics(oracle_rankings, true_roots),
            "predicted_fault": _metrics(predicted_rankings, true_roots),
            "prior_only": _metrics(prior_rankings, true_roots),
        },
        "examples": [
            {
                "incident_id": merged["incident_id"].iloc[i],
                "true_fault": true_faults[i],
                "predicted_fault": predicted_faults[i],
                "true_root": true_roots[i],
                "top3": [entry["service"] for entry in predicted_rankings[i][:3]],
                "correct_top1": predicted_rankings[i][0]["service"] == true_roots[i],
            }
            for i in range(min(5, len(merged)))
        ],
    }

    metrics_dir = project_path("artifacts/metrics")
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with open(metrics_dir / "root_cause_eval.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result["metrics"], indent=2))
    print(f"classification accuracy: {result['incident_classifier_accuracy']}")
    print(f"saved {metrics_dir / 'root_cause_eval.json'}")


if __name__ == "__main__":
    main()
