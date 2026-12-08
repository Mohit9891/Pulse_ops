"""Tests for the synthetic microservices simulator and dataset builder."""
import json

import numpy as np
import pandas as pd
import pytest

from simulator.build_dataset import build
from simulator.generator import generate_incidents, verify_incident
from simulator.scenarios import FAULTS, FAULT_BY_NAME, SERVICES, parse_event


class TestGeneration:
    def test_balanced_and_deterministic(self):
        a = generate_incidents(n_per_fault=20, seed=7)
        b = generate_incidents(n_per_fault=20, seed=7)
        assert len(a) == 6 * 20
        assert a["fault_type"].value_counts().tolist() == [20] * 6
        pd.testing.assert_frame_equal(a, b)

    def test_roots_are_candidates_and_signatures_present(self):
        incidents = generate_incidents(n_per_fault=15, seed=1)
        for incident in incidents.to_dict("records"):
            fault = FAULT_BY_NAME[incident["fault_type"]]
            assert incident["root_cause_service"] in fault.roots
            verify_incident(incident)

    def test_events_parse_to_known_services(self):
        incidents = generate_incidents(n_per_fault=5, seed=3)
        for events in incidents["events"]:
            for token in events:
                service, template = parse_event(token)
                assert service in SERVICES
                assert template

    def test_lengths_fit_default_window(self):
        incidents = generate_incidents(n_per_fault=50, seed=2)
        assert incidents["n_events"].max() <= 64
        assert incidents["n_events"].min() >= 1

    def test_invalid_n_per_fault(self):
        with pytest.raises(ValueError):
            generate_incidents(n_per_fault=0)


class TestBuildDataset:
    def test_artifacts_and_split(self, tmp_path):
        stats = build(
            out_dir=str(tmp_path), n_per_fault=40, seed=42, max_len=64
        )
        out = tmp_path
        for name in (
            "incidents.parquet",
            "sequences_ids.npy",
            "sequences_masks.npy",
            "sequences_meta.parquet",
            "synthetic_vocab.json",
            "split.json",
            "stats.json",
        ):
            assert (out / name).exists(), name

        meta = pd.read_parquet(out / "sequences_meta.parquet")
        ids = np.load(out / "sequences_ids.npy")
        masks = np.load(out / "sequences_masks.npy")
        split = json.loads((out / "split.json").read_text(encoding="utf-8"))

        assert ids.shape == (len(meta), 64)
        assert masks.shape == ids.shape
        assert set(meta["split"]) == {"train", "val", "test"}
        assert stats["n_incidents"] == 240
        assert stats["vocab_size"] > 2
        assert stats["truncated_incidents"] == 0

        # split is disjoint by incident and covers everything
        assert not (set(split["train"]) & set(split["val"]))
        assert not (set(split["train"]) & set(split["test"]))
        assert not (set(split["val"]) & set(split["test"]))
        assert set(split["train"]) | set(split["val"]) | set(split["test"]) == set(
            meta["incident_id"]
        )

        # padding invariant: mask 0 <=> id 0
        assert (ids[masks == 0] == 0).all()
        assert (masks[:, 0] == 1).all()  # every incident starts with an event

    def test_each_test_class_present(self, tmp_path):
        build(out_dir=str(tmp_path), n_per_fault=40, seed=5)
        meta = pd.read_parquet(tmp_path / "sequences_meta.parquet")
        counts = meta[meta["split"] == "test"]["label"].value_counts()
        assert len(counts) == 6
        assert counts.min() >= 1


class TestScenarios:
    def test_six_faults_five_services(self):
        assert len(FAULTS) == 6
        assert len(SERVICES) == 5
        assert len({f.name for f in FAULTS}) == 6

    def test_every_fault_has_signature_templates(self):
        for fault in FAULTS:
            assert fault.signatures
            assert fault.roots
            assert fault.propagation
