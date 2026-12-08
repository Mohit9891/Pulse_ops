# PulseOps

**Transformer-Based Intelligent Log Anomaly Detection and Incident Analysis**

*Status: Phase 2 complete — baselines measured, Transformer architecture
validated. Phase 3 (masked-event training + anomaly scoring) next.*

PulseOps analyzes distributed-system logs, learns normal event patterns with a
compact custom Transformer encoder (PyTorch), detects anomalous sequences,
classifies incident types, and ranks potential root causes with supporting
evidence — exposed through FastAPI and a Streamlit dashboard.

## Development phases

| Phase | Scope | Status |
|---|---|---|
| 1. Data foundation | log parsing, templates, event vocab, sequences, sliding windows, leak-safe split | **complete** (2026-11-19) |
| 2. Models | Isolation Forest / TF-IDF+LogReg baselines, custom Transformer encoder | **complete** (2026-12-04) |
| 3. Learning & evaluation | masked-event training, anomaly scoring, incident classification, root-cause ranking | next |
| 4. AI engineering | FastAPI, SQLite logging, monitoring/drift, Streamlit, Docker, tests | pending |

## Phase 1 measured results (HDFS_v1)

| Metric | Value |
|---|---|
| Sessions (blocks) | 575,061 |
| Anomalous sessions | 16,838 (**2.93%**, 1:33 imbalance) |
| Session length (mean / p99 / max) | 19.4 / 33 / 298 events |
| Event vocabulary | 29 templates (+PAD/UNK) |
| Sliding windows (16, stride 4) | 1,295,307 (padding only 4.4%) |
| Split by block | 402,543 train / 86,260 val / 86,258 test |
| Pipeline runtime (laptop CPU) | 29.3 s |

Full details: `notebooks/01_data_exploration.ipynb`, `docs/experiments.md` (Run 002).

## Phase 2 measured results (HDFS_v1 test split, 86,258 blocks)

| Model | F1 | PR-AUC | ROC-AUC | Training |
|---|---:|---:|---:|---|
| Isolation Forest (unsupervised, L1-normalized frequencies) | 0.718 | 0.852 | 0.994 | 32.8 s |
| TF-IDF + Logistic Regression (supervised) | 0.973 | 0.998 | 1.000 | 16.4 s |
| Custom Transformer encoder | *architecture validated — training in Phase 3* | | | |

Transformer architecture (hand-built attention/FFN/residual/LayerNorm):

| Property | Value |
|---|---|
| Parameters | **275,231** |
| Layers / heads / embed / FFN | 2 / 4 / 128 / 256 |
| Max sequence length | 16 (matches p99 session length 33 with 4.4% padding) |
| Masking | padding excluded from attention keys and pooled representations |

Run: `python -m src.training.train_baseline` → `artifacts/metrics/baselines.json`.

## Dataset

- **HDFS_v1** (LogHub / LogParser, Zenodo record 8196385): 11.2M log lines,
  575,061 block sessions, ~2.9% anomalous blocks.
  Labels exist at **block level** only — all train/test splitting is done by
  block id to prevent leakage.
- Dev sample: `HDFS_2k` (2,000-line extract from LogHub) for fast iteration.

Datasets are not committed; see `data/README.md` for placement.

## Setup (Windows, Python 3.12)

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
# CPU-only torch (recommended on Windows):
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Training on Colab (GPU)

A free T4 GPU is supported. See `docs/colab_training.md`, or open the
ready-to-run notebook:

https://colab.research.google.com/github/Mohit9891/Pulse_ops/blob/main/notebooks/02_colab_training.ipynb

Do **not** install `requirements.lock.txt` on Colab — it pins the CPU-only torch wheel.

## Running the Phase 1 pipeline

```bash
# 1. place HDFS_v1 in data/raw/HDFS_v1/ (see data/README.md)
# 2. build all artifacts (vocab, sequences, windows, split)
python -m src.data.preprocess
# 3. verify
pytest
jupyter notebook notebooks/01_data_exploration.ipynb

# 4. baselines (Phase 2)
python -m src.training.train_baseline

# 5. masked-event training + anomaly evaluation (Phase 3, CPU ~20 min)
python -m src.training.train_transformer
python -m src.training.evaluate_transformer

# 6. synthetic incident classification + root-cause ranking (Phase 3)
python -m simulator.build_dataset
python -m src.training.train_incident_classifier
python -m src.root_cause.evaluate
```

Generated artifacts (not committed):

| File | Content |
|---|---|
| `data/processed/event_vocab.json` | `<PAD>`=0, `<UNK>`=1, 29 event ids |
| `data/processed/sequences.parquet` | one row per block (575,061) |
| `data/processed/windows_ids.npy` | int32 `[1295307, 16]` |
| `data/processed/windows_masks.npy` | int8 `[1295307, 16]` |
| `data/processed/windows_meta.parquet` | window_id, block_id, label, split |
| `data/processed/split.json` | block-level train/val/test assignment |

Load a batch for training:

```python
from src.features.dataset import PulseOpsWindowDataset
ds = PulseOpsWindowDataset.from_arrays(
    "data/processed/windows_meta.parquet",
    "data/processed/windows_ids.npy",
    "data/processed/windows_masks.npy",
    split="train",
)
# ds[i] -> {"event_ids": [16], "mask": [16], "label": scalar}
```
