"""Root-cause ranking over the service dependency graph (Phase 3).

Given one incident's event sequence and a fault type, rank the 5 services as
candidate root causes. The score has three interpretable components:

    evidence : fault-lift weighted count of events emitted by each service
               (learned from training incidents: how much a token's frequency
               increases for this fault type)
    prior    : P(service is root | fault type), learned from training incidents
    graph    : 1 if the service is graph-related to a propagation emitter
               (upstream_5xx / upstream_timeout / ... tokens)

Final score = 0.65 * evidence + 0.25 * prior + 0.10 * graph.

The ranker never sees the true root at evaluation time; it is evaluated with
both the oracle fault type and the incident classifier's predicted fault type.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import pandas as pd

from src.root_cause.dependency_graph import DependencyGraph

SERVICE_SEPARATOR = "::"
DEFAULT_WEIGHTS = {"evidence": 0.65, "prior": 0.25, "graph": 0.10}


def parse_token(token: str) -> tuple[str, str]:
    service, _, template = token.partition(SERVICE_SEPARATOR)
    if not template:
        raise ValueError(f"invalid event token: {token!r}")
    return service, template


class RootCauseRanker:
    def __init__(
        self,
        graph: DependencyGraph,
        propagation_templates: set[str] | None = None,
        weights: dict[str, float] | None = None,
        smoothing: float = 1.0,
    ):
        self.graph = graph
        self.propagation_templates = set(propagation_templates or ())
        self.weights = dict(DEFAULT_WEIGHTS)
        if weights:
            self.weights.update(weights)
        if not math.isclose(sum(self.weights.values()), 1.0, abs_tol=1e-9):
            raise ValueError("ranking weights must sum to 1.0")
        self.smoothing = smoothing
        self.prior: dict[str, dict[str, float]] = {}
        self.token_weights: dict[str, dict[str, float]] = {}
        self._services = list(graph.services)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def fit(self, incidents: pd.DataFrame) -> "RootCauseRanker":
        """Learn priors and fault-lift token weights from labelled incidents.

        ``incidents`` needs columns: fault_type, root_cause_service, events
        (list of ``service::template`` strings).
        """
        required = {"fault_type", "root_cause_service", "events"}
        missing = required - set(incidents.columns)
        if missing:
            raise ValueError(f"incidents missing columns: {sorted(missing)}")

        root_counts: dict[str, Counter] = defaultdict(Counter)
        token_counts: dict[str, Counter] = defaultdict(Counter)
        total_tokens: Counter = Counter()

        for row in incidents.itertuples(index=False):
            fault = row.fault_type
            root_counts[fault][row.root_cause_service] += 1
            for token in row.events:
                token_counts[fault][token] += 1
                total_tokens[token] += 1

        n_all_tokens = sum(total_tokens.values())

        # P(root | fault), Laplace-smoothed over all graph services
        for fault, counts in root_counts.items():
            n = sum(counts.values())
            denom = n + self.smoothing * len(self._services)
            self.prior[fault] = {
                service: (counts.get(service, 0) + self.smoothing) / denom
                for service in self._services
            }

        # fault-lift: log(P(token | fault) / P(token | all)), clipped at 0
        for fault, counts in token_counts.items():
            n_fault = sum(counts.values())
            weights: dict[str, float] = {}
            for token, count in counts.items():
                p_fault = count / max(1, n_fault)
                p_all = total_tokens[token] / max(1, n_all_tokens)
                lift = p_fault / max(p_all, 1e-12)
                weight = max(0.0, math.log(lift))
                if weight > 0.0:
                    weights[token] = weight
            self.token_weights[fault] = weights
        return self

    # ------------------------------------------------------------------
    # Ranking
    # ------------------------------------------------------------------
    def _normalize(self, values: dict[str, float]) -> dict[str, float]:
        maximum = max(values.values(), default=0.0)
        if maximum <= 0.0:
            return {service: 0.0 for service in values}
        return {service: value / maximum for service, value in values.items()}

    def rank(self, events: list[str], fault_type: str) -> list[dict]:
        """Return candidate services sorted by score (best first).

        Each entry: service, score, evidence, prior, graph.
        """
        if fault_type not in self.token_weights:
            raise KeyError(f"ranker was not fitted on fault type {fault_type!r}")

        token_weights = self.token_weights[fault_type]
        evidence_raw = {service: 0.0 for service in self._services}
        emitters: set[str] = set()

        for token in events:
            service, template = parse_token(token)
            evidence_raw[service] += token_weights.get(token, 0.0)
            if template in self.propagation_templates:
                emitters.add(service)

        evidence = self._normalize(evidence_raw)
        prior_raw = self.prior.get(
            fault_type, {service: 1.0 / len(self._services) for service in self._services}
        )
        prior = self._normalize(prior_raw)
        graph = {
            service: (
                1.0 if emitters and any(self.graph.related(service, e) for e in emitters) else 0.0
            )
            for service in self._services
        }

        ranked = []
        for service in self._services:
            score = (
                self.weights["evidence"] * evidence[service]
                + self.weights["prior"] * prior[service]
                + self.weights["graph"] * graph[service]
            )
            ranked.append(
                {
                    "service": service,
                    "score": round(score, 6),
                    "evidence": round(evidence[service], 6),
                    "prior": round(prior[service], 6),
                    "graph": graph[service],
                }
            )
        ranked.sort(key=lambda item: (-item["score"], item["service"]))
        return ranked

    def rank_prior_only(self, fault_type: str) -> list[dict]:
        """Ablation: rank by learned prior alone (no event evidence)."""
        prior_raw = self.prior.get(
            fault_type, {service: 1.0 / len(self._services) for service in self._services}
        )
        prior = self._normalize(prior_raw)
        ranked = [
            {"service": service, "score": prior[service], "evidence": 0.0,
             "prior": prior[service], "graph": 0.0}
            for service in self._services
        ]
        ranked.sort(key=lambda item: (-item["score"], item["service"]))
        return ranked


def top_k_accuracy(rankings: list[list[dict]], truth: list[str], k: int) -> float:
    """Fraction of incidents whose true root is in the top-k candidates."""
    if len(rankings) != len(truth):
        raise ValueError("rankings and truth must have the same length")
    if not rankings:
        return 0.0
    hits = sum(
        truth[i] in [entry["service"] for entry in ranking[:k]]
        for i, ranking in enumerate(rankings)
    )
    return hits / len(rankings)


def mean_reciprocal_rank(rankings: list[list[dict]], truth: list[str]) -> float:
    """Mean of 1/rank of the true root (0 if absent)."""
    if len(rankings) != len(truth):
        raise ValueError("rankings and truth must have the same length")
    if not rankings:
        return 0.0
    total = 0.0
    for ranking, root in zip(rankings, truth):
        for position, entry in enumerate(ranking, start=1):
            if entry["service"] == root:
                total += 1.0 / position
                break
    return total / len(rankings)
