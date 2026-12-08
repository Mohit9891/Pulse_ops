"""Service dependency graph used by the root-cause ranker."""
from __future__ import annotations

from collections.abc import Iterable, Mapping


class DependencyGraph:
    """Directed caller -> callee graph with transitive queries.

    ``DependencyGraph({"api-gateway": ("auth-service", "order-service"), ...})``
    means api-gateway calls auth-service and order-service.
    """

    def __init__(self, dependencies: Mapping[str, Iterable[str]]):
        self.edges: dict[str, tuple[str, ...]] = {
            str(caller): tuple(dict.fromkeys(str(c) for c in callees))
            for caller, callees in dependencies.items()
        }
        services = set(self.edges)
        for callees in self.edges.values():
            services.update(callees)
        if not services:
            raise ValueError("dependency graph must contain at least one service")
        self.services: tuple[str, ...] = tuple(sorted(services))
        self._downstream = {s: self._reachable(s) for s in self.services}
        self._upstream = {
            s: frozenset(other for other in self.services if s in self._downstream[other])
            for s in self.services
        }

    def _reachable(self, start: str) -> frozenset[str]:
        seen: set[str] = set()
        stack = list(self.edges.get(start, ()))
        while stack:
            node = stack.pop()
            if node in seen or node == start:
                continue
            seen.add(node)
            stack.extend(self.edges.get(node, ()))
        return frozenset(seen)

    def downstream(self, service: str) -> frozenset[str]:
        """All services reachable from ``service`` (excluding itself)."""
        if service not in self._downstream:
            raise KeyError(f"unknown service: {service}")
        return self._downstream[service]

    def upstream(self, service: str) -> frozenset[str]:
        """All services that can reach ``service`` (excluding itself)."""
        if service not in self._upstream:
            raise KeyError(f"unknown service: {service}")
        return self._upstream[service]

    def related(self, a: str, b: str) -> bool:
        """True if a and b are connected by a directed path (either way)."""
        if a == b:
            return True
        return b in self.downstream(a) or a in self.downstream(b)

    def is_downstream(self, candidate: str, source: str) -> bool:
        return candidate in self.downstream(source)
