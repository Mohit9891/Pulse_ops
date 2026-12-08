"""Generate labelled synthetic incidents for the microservice environment."""
from __future__ import annotations

import numpy as np
import pandas as pd

from simulator.scenarios import (
    FAULTS,
    FAULT_BY_NAME,
    NORMAL_TEMPLATES,
    SERVICES,
    SERVICE_SEPARATOR,
    SHARED_SYMPTOMS,
    FaultScenario,
    downstream_services,
    event_token,
    upstream_callers,
)


def _add(events: list[tuple[float, str]], time: float, service: str, template: str) -> None:
    events.append((time, event_token(service, template)))


def _generate_one(
    rng: np.random.Generator, fault: FaultScenario, incident_id: str
) -> dict:
    root = str(rng.choice(fault.roots))
    events: list[tuple[float, str]] = []

    # normal background traffic from every service
    for service in SERVICES:
        n = int(rng.integers(2, 5))
        for _ in range(n):
            template = str(rng.choice(NORMAL_TEMPLATES[service]))
            _add(events, float(rng.uniform(0.0, 100.0)), service, template)

    # fault signature concentrated on the root-cause service.
    # 12% of incidents have a weak signal (only one signature family, fewer
    # repeats), which makes incident type genuinely ambiguous rather than a
    # trivial template lookup.
    weak_signal = bool(rng.random() < 0.12)
    signature_templates = (
        (str(rng.choice(fault.signatures)),) if weak_signal else fault.signatures
    )
    for template in signature_templates:
        n = int(rng.integers(1, 3)) if weak_signal else int(rng.integers(1, 4))
        for _ in range(n):
            _add(events, float(rng.uniform(25.0, 100.0)), root, template)

    # shared symptoms: present in every fault, no discriminative value
    for _ in range(int(rng.integers(2, 5))):
        template = str(rng.choice(SHARED_SYMPTOMS))
        _add(events, float(rng.uniform(10.0, 100.0)), root, template)

    # upstream callers notice the degraded dependency
    callers = upstream_callers(root)
    if callers:
        for caller in callers:
            n = int(rng.integers(1, 4))
            for _ in range(n):
                _add(events, float(rng.uniform(45.0, 100.0)), caller, fault.propagation)
    else:
        # root has no upstream caller (api-gateway): its callees see cancellations
        for callee in downstream_services(root):
            n = int(rng.integers(1, 4))
            for _ in range(n):
                _add(events, float(rng.uniform(45.0, 100.0)), callee, "request_cancelled")

    # realistic ambiguity: a few signature events leak to another service
    if not weak_signal and rng.random() < 0.50:
        other = str(rng.choice([s for s in SERVICES if s != root]))
        template = str(rng.choice(fault.signatures))
        for _ in range(int(rng.integers(1, 4))):
            _add(events, float(rng.uniform(30.0, 100.0)), other, template)

    # label noise: occasional unrelated fault-looking event
    if rng.random() < 0.35:
        other_fault = str(rng.choice([f.name for f in FAULTS if f.name != fault.name]))
        other_scenario = FAULT_BY_NAME[other_fault]
        service = str(rng.choice(SERVICES))
        template = str(rng.choice(other_scenario.signatures))
        for _ in range(int(rng.integers(1, 3))):
            _add(events, float(rng.uniform(20.0, 100.0)), service, template)

    events.sort(key=lambda item: item[0])
    return {
        "incident_id": incident_id,
        "fault_type": fault.name,
        "root_cause_service": root,
        "events": [token for _, token in events],
        "n_events": len(events),
    }


def generate_incidents(
    n_per_fault: int = 1200,
    seed: int = 42,
) -> pd.DataFrame:
    """Return a balanced, deterministic incident table.

    Columns: incident_id, fault_type, root_cause_service, events (list[str]),
    n_events. ``n_per_fault`` incidents are generated for each of the 6 faults.
    """
    if n_per_fault < 1:
        raise ValueError("n_per_fault must be >= 1")
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    counter = 0
    for fault in FAULTS:
        for _ in range(n_per_fault):
            incident_id = f"inc-{counter:07d}"
            rows.append(_generate_one(rng, fault, incident_id))
            counter += 1
    frame = pd.DataFrame(rows)
    # shuffle so consecutive rows are not grouped by fault (split is stratified)
    return frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def verify_incident(incident: dict) -> None:
    """Basic structural checks for one generated incident."""
    fault = next(f for f in FAULTS if f.name == incident["fault_type"])
    if incident["root_cause_service"] not in fault.roots:
        raise ValueError("root cause is not a candidate root for this fault")
    root_prefix = incident["root_cause_service"] + SERVICE_SEPARATOR
    signatures = set(fault.signatures)
    root_signature_events = [
        token for token in incident["events"]
        if token.startswith(root_prefix) and token.split(SERVICE_SEPARATOR, 1)[1] in signatures
    ]
    if not root_signature_events:
        raise ValueError("incident has no fault-signature event at the root service")
