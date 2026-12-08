"""Synthetic microservices environment used for incident analysis (Phase 3).

HDFS_v1 provides labels for *anomalous vs normal* only, never for incident
type or root cause. To evaluate the incident classifier and the root-cause
ranker we generate a small, fully-labelled microservice environment:

    5 services, 6 fault scenarios, a realistic call graph, and per-incident
    ground truth (fault type + root-cause service).

The generator is deterministic given a seed. Scenario design goals:

- Each fault has a small set of **signature templates** emitted mostly by the
  root-cause service (plus noise elsewhere), so root-cause ranking requires
  evidence rather than just fault-type lookup.
- Each fault can occur on more than one plausible root service, so the prior
  is informative but not deterministic.
- Upstream callers of the root emit **propagation templates** (`upstream_5xx`,
  `upstream_timeout`, `upstream_401`), which the dependency graph can exploit.
"""
from __future__ import annotations

from dataclasses import dataclass

SERVICES: tuple[str, ...] = (
    "api-gateway",
    "auth-service",
    "order-service",
    "payment-service",
    "inventory-service",
)

# caller -> callees
DEPENDENCIES: dict[str, tuple[str, ...]] = {
    "api-gateway": ("auth-service", "order-service"),
    "auth-service": (),
    "order-service": ("payment-service", "inventory-service"),
    "payment-service": (),
    "inventory-service": (),
}

NORMAL_TEMPLATES: dict[str, tuple[str, ...]] = {
    "api-gateway": ("request_received", "route_selected", "response_sent", "health_check_ok"),
    "auth-service": ("token_validated", "session_created", "cache_hit", "health_check_ok"),
    "order-service": ("order_validated", "db_query_ok", "order_queued", "health_check_ok"),
    "payment-service": ("payment_authorized", "db_query_ok", "receipt_emitted", "health_check_ok"),
    "inventory-service": ("stock_reserved", "db_query_ok", "cache_hit", "health_check_ok"),
}

PROPAGATION_TEMPLATES: tuple[str, ...] = (
    "upstream_5xx",
    "upstream_timeout",
    "upstream_401",
    "request_cancelled",
)

# Symptoms shared by every fault: they add realistic noise but do not
# discriminate between incident types.
SHARED_SYMPTOMS: tuple[str, ...] = ("latency_spike", "error_rate_high", "retry_storm")

SERVICE_SEPARATOR = "::"


@dataclass(frozen=True)
class FaultScenario:
    name: str
    roots: tuple[str, ...]
    signatures: tuple[str, ...]
    propagation: str


FAULTS: tuple[FaultScenario, ...] = (
    FaultScenario(
        name="network_latency",
        roots=("api-gateway", "auth-service"),
        signatures=("network_timeout", "slow_response", "packet_loss"),
        propagation="upstream_timeout",
    ),
    FaultScenario(
        name="db_pool_exhaustion",
        roots=("order-service", "inventory-service"),
        signatures=("db_pool_exhausted", "query_timeout", "connection_refused"),
        propagation="upstream_5xx",
    ),
    FaultScenario(
        name="memory_leak",
        roots=("payment-service", "order-service"),
        signatures=("heap_usage_high", "gc_pause_long", "oom_killed"),
        propagation="upstream_5xx",
    ),
    FaultScenario(
        name="disk_io_saturation",
        roots=("inventory-service", "payment-service"),
        signatures=("disk_io_wait", "write_timeout", "fs_readonly"),
        propagation="upstream_5xx",
    ),
    FaultScenario(
        name="auth_failure_storm",
        roots=("auth-service", "api-gateway"),
        signatures=("invalid_token", "auth_denied", "token_expired"),
        propagation="upstream_401",
    ),
    FaultScenario(
        name="dependency_timeout",
        roots=("payment-service", "inventory-service"),
        signatures=("circuit_breaker_open", "downstream_timeout", "retry_exhausted"),
        propagation="upstream_timeout",
    ),
)

FAULT_NAMES: tuple[str, ...] = tuple(f.name for f in FAULTS)
FAULT_BY_NAME: dict[str, FaultScenario] = {f.name: f for f in FAULTS}


def event_token(service: str, template: str) -> str:
    """Canonical event id used in synthetic sequences (service is part of it)."""
    return f"{service}{SERVICE_SEPARATOR}{template}"


def parse_event(token: str) -> tuple[str, str]:
    """Split an event id into (service, template)."""
    service, _, template = token.partition(SERVICE_SEPARATOR)
    if not template:
        raise ValueError(f"invalid synthetic event id: {token!r}")
    return service, template


def upstream_callers(service: str) -> tuple[str, ...]:
    """Services that call ``service`` (direct edges only)."""
    return tuple(caller for caller, callees in DEPENDENCIES.items() if service in callees)


def downstream_services(service: str) -> tuple[str, ...]:
    """Direct callees of ``service``."""
    return DEPENDENCIES.get(service, ())


def all_event_tokens() -> list[str]:
    """Every event id the simulator can emit (used to build the vocabulary)."""
    tokens: list[str] = []
    for service, templates in NORMAL_TEMPLATES.items():
        tokens.extend(event_token(service, t) for t in templates)
    for fault in FAULTS:
        for service in SERVICES:
            tokens.extend(event_token(service, t) for t in fault.signatures)
    for service in SERVICES:
        tokens.extend(event_token(service, t) for t in PROPAGATION_TEMPLATES)
        tokens.extend(event_token(service, t) for t in SHARED_SYMPTOMS)
    return sorted(set(tokens))
