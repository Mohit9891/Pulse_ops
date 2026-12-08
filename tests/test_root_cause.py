"""Tests for the dependency graph and root-cause ranker."""
import pandas as pd
import pytest

from simulator.generator import generate_incidents
from simulator.scenarios import DEPENDENCIES, PROPAGATION_TEMPLATES
from src.root_cause.dependency_graph import DependencyGraph
from src.root_cause.ranker import (
    RootCauseRanker,
    mean_reciprocal_rank,
    top_k_accuracy,
)


def _graph():
    return DependencyGraph(DEPENDENCIES)


class TestDependencyGraph:
    def test_transitive_downstream(self):
        graph = _graph()
        assert graph.downstream("api-gateway") == frozenset(
            {"auth-service", "order-service", "payment-service", "inventory-service"}
        )
        assert graph.downstream("order-service") == frozenset(
            {"payment-service", "inventory-service"}
        )
        assert graph.downstream("payment-service") == frozenset()

    def test_upstream(self):
        graph = _graph()
        assert graph.upstream("payment-service") == frozenset(
            {"order-service", "api-gateway"}
        )
        assert graph.upstream("api-gateway") == frozenset()

    def test_related(self):
        graph = _graph()
        assert graph.related("api-gateway", "payment-service")
        assert graph.related("payment-service", "api-gateway")
        assert graph.related("auth-service", "auth-service")
        assert not graph.related("auth-service", "payment-service")

    def test_unknown_service_raises(self):
        graph = _graph()
        with pytest.raises(KeyError):
            graph.downstream("nope")
        with pytest.raises(KeyError):
            graph.upstream("nope")


def _incident(incident_id, fault, root, events):
    return {
        "incident_id": incident_id,
        "fault_type": fault,
        "root_cause_service": root,
        "events": events,
    }


def _training_frame():
    rows = []
    # memory_leak mostly on payment-service, sometimes order-service
    for i in range(9):
        rows.append(
            _incident(
                f"ml-pay-{i}", "memory_leak", "payment-service",
                [
                    "payment-service::heap_usage_high",
                    "payment-service::gc_pause_long",
                    "payment-service::request_completed",
                    "order-service::upstream_5xx",
                ],
            )
        )
    rows.append(
        _incident(
            "ml-order", "memory_leak", "order-service",
            [
                "order-service::heap_usage_high",
                "order-service::gc_pause_long",
                "order-service::request_completed",
                "api-gateway::upstream_5xx",
            ],
        )
    )
    return pd.DataFrame(rows)


class TestRanker:
    def test_evidence_ranks_root_first(self):
        ranker = RootCauseRanker(
            _graph(), propagation_templates=set(PROPAGATION_TEMPLATES)
        ).fit(_training_frame())
        ranked = ranker.rank(
            [
                "payment-service::heap_usage_high",
                "payment-service::heap_usage_high",
                "payment-service::gc_pause_long",
                "order-service::upstream_5xx",
                "api-gateway::request_received",
            ],
            "memory_leak",
        )
        assert [entry["service"] for entry in ranked][:2] == [
            "payment-service",
            "order-service",
        ]
        assert ranked[0]["score"] > ranked[1]["score"]

    def test_prior_only_follows_training_frequency(self):
        ranker = RootCauseRanker(_graph()).fit(_training_frame())
        ranked = ranker.rank_prior_only("memory_leak")
        assert ranked[0]["service"] == "payment-service"
        assert ranked[-1]["service"] in {"auth-service", "inventory-service"}

    def test_graph_bonus_breaks_ties(self):
        # equal evidence, but payment is related to the order propagation emitter
        ranker = RootCauseRanker(
            _graph(), propagation_templates=set(PROPAGATION_TEMPLATES)
        ).fit(_training_frame())
        ranked = ranker.rank(["order-service::upstream_5xx"], "memory_leak")
        by_service = {entry["service"]: entry for entry in ranked}
        assert by_service["payment-service"]["graph"] == 1.0
        assert by_service["auth-service"]["graph"] == 0.0

    def test_unknown_fault_raises(self):
        ranker = RootCauseRanker(_graph()).fit(_training_frame())
        with pytest.raises(KeyError):
            ranker.rank([], "no_such_fault")

    def test_invalid_weights(self):
        with pytest.raises(ValueError):
            RootCauseRanker(_graph(), weights={"evidence": 0.5, "prior": 0.4, "graph": 0.2})


class TestRankingMetrics:
    def _rankings(self):
        return [
            [{"service": "a"}, {"service": "b"}, {"service": "c"}],
            [{"service": "b"}, {"service": "a"}, {"service": "c"}],
            [{"service": "c"}, {"service": "b"}, {"service": "a"}],
        ]

    def test_top_k(self):
        rankings = self._rankings()
        truth = ["a", "a", "a"]
        assert top_k_accuracy(rankings, truth, 1) == pytest.approx(1 / 3)
        assert top_k_accuracy(rankings, truth, 2) == pytest.approx(2 / 3)
        assert top_k_accuracy(rankings, truth, 3) == 1.0

    def test_mrr(self):
        rankings = self._rankings()
        truth = ["a", "a", "a"]
        assert mean_reciprocal_rank(rankings, truth) == pytest.approx(
            (1.0 + 0.5 + 1 / 3) / 3
        )

    def test_empty(self):
        assert top_k_accuracy([], [], 1) == 0.0
        assert mean_reciprocal_rank([], []) == 0.0


class TestEndToEndSynthetic:
    def test_ranker_recovers_generated_roots(self):
        incidents = generate_incidents(n_per_fault=80, seed=11)
        ranker = RootCauseRanker(
            _graph(), propagation_templates=set(PROPAGATION_TEMPLATES)
        ).fit(incidents)
        oracle = [
            ranker.rank(row.events, row.fault_type)
            for row in incidents.itertuples(index=False)
        ]
        truth = incidents["root_cause_service"].tolist()
        assert top_k_accuracy(oracle, truth, 1) > 0.90
        assert top_k_accuracy(oracle, truth, 3) > 0.99
