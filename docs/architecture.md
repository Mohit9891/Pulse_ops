# PulseOps architecture

## Layered design (no layer imports upward)

```text
configs/*.yaml
     │
     ▼
src/data ──────────────► artifacts (data/processed, artifacts/*)
  load_data.py              event_vocab.json
  parse_logs.py             sequences.parquet
  preprocess.py             windows.parquet
     │                      split.json
     ▼
src/features
  event_mapping.py       (vocab, shared by train + inference)
  sequence_builder.py    (windows, padding, split)
  dataset.py             (PyTorch Dataset)
     │
     ▼
src/models  ── training ── inference ── monitoring ── root_cause
  (Phase 2-4)
     │
     ▼
api/  (FastAPI)  ◄── dashboard/ (Streamlit, talks HTTP only)
```

Rules enforced by this layout:

1. `src/data` never imports `api/`; pipeline runs without a server.
2. The Transformer never loads datasets — it receives tensors from
   `src/features/dataset.py`.
3. The dashboard never loads model weights — it calls the API.
4. Training and inference share `EventVocab` loaded from the single
   `event_vocab.json` artifact.

## Data flow (Phase 1)

```text
raw HDFS line ──► block-id regex ──► group by block ──► session events
                                   │
        EventSequence.txt ─────────┘ (pre-grouped path)
                                   ▼
                    EventVocab (PAD=0, UNK=1, events from 2)
                                   ▼
             sliding windows (16, stride 4) + padding + mask
                                   ▼
                   leak-proof split by block_id (70/15/15, seed 42)
                                   ▼
        windows.parquet ──► PulseOpsWindowDataset ──► model input
```

## Artifact contract

| Artifact | Producer | Consumers |
|---|---|---|
| `event_vocab.json` | `src/data/preprocess.py` | training, inference, API |
| `sequences.parquet` | `src/data/preprocess.py` | baselines, analysis |
| `windows_ids.npy` + `windows_masks.npy` | `src/data/preprocess.py` | all models (dense arrays: ~4M windows fit in ~300 MB) |
| `windows_meta.parquet` | `src/data/preprocess.py` | all models (window_id, block_id, label, split) |
| `split.json` | `src/data/preprocess.py` | evaluation, tests |
| `artifacts/metrics/phase1_stats.json` | `src/data/preprocess.py` | docs, notebook |
| `transformer_v1.pt` | `src/training/train_transformer.py` | scoring, API |
| `anomaly_threshold.json` | `src/training/evaluate_transformer.py` | API, monitoring |
| `transformer_eval.json` | `src/training/evaluate_transformer.py` | docs, comparison |
| `transformer_{val,test}_blocks.parquet` | `src/training/evaluate_transformer.py` | dashboard, monitoring |
| `data/synthetic/*` | `simulator/build_dataset.py` | incident classifier, root-cause ranker |
| `incident_classifier.pt` | `src/training/train_incident_classifier.py` | API |
| `incident_classification.json` | `src/training/train_incident_classifier.py` | docs |
| `root_cause_eval.json` | `src/root_cause/evaluate.py` | docs |

## Phase 3 module map

```text
src/features/dataset.py ──► src/models/transformer.py ──► src/training/train_transformer.py
                                   │                              │
                                   ▼                              ▼
                        src/training/masking.py        artifacts/model/transformer_v1.pt
                                   │                              │
                                   ▼                              ▼
                        src/inference/scoring.py ◄── src/training/evaluate_transformer.py
                                                                  │
                                                                  ▼
                                                     transformer_eval.json + block scores

simulator/build_dataset.py ──► data/synthetic ──► src/training/train_incident_classifier.py
                                                          │
                                                          ▼
                                            incident_test_predictions.parquet
                                                          │
                                                          ▼
src/root_cause/dependency_graph.py + ranker.py ◄── src/root_cause/evaluate.py
```
