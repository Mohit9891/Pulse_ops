# PulseOps experiments log

Every training/data run is recorded here (plan Section 20): dataset version,
split, seed, configuration, and measured results. Do not edit historical
entries — append a new one.

---

## Phase 1 — data pipeline

### Run 001 — dev smoke test (HDFS_2k sample)

- Date: 2026-11-13
- Dataset: HDFS_2k (2,000-line LogHub extract), `use_sample: true`
- Command: `python -m src.data.preprocess`
- Config: window=16, stride=4, split=70/15/15, seed=42
- Results:
  - sessions: 1,994
  - event templates: 16
  - windows: 1,994
  - split blocks: train 1,396 / val 299 / test 299
  - elapsed: 1.94 s
- Notes: sample is unlabeled and sessions are ~1 event long (2k lines spread
  across ~2k blocks) — smoke test only, not representative of HDFS.

### Run 002 — full HDFS_v1

- Date: 2026-11-19
- Dataset: HDFS_v1 (Zenodo 8196385): `Event_traces.csv` (575,061 block sessions),
  labels from `anomaly_label.csv`
- Command: `python -m src.data.preprocess`
- Config: window=16, stride=4, split=70/15/15, seed=42
- Results:
  - sessions: 575,061 (16,838 anomalous = 2.93%; imbalance 1:33.2)
  - session length: mean 19.43, median 19, p95 28, p99 33, max 298
  - vocab: 29 event types (+PAD/UNK = 31)
  - windows: 1,295,307 (padding share 4.4%)
  - split blocks: train 402,543 / val 86,260 / test 86,258
  - split windows: train 906,791 / val 194,169 / test 194,347
  - anomaly window ratio: 3.45%
  - elapsed: 29.3 s (laptop CPU)
- Notes: block-level split disjoint by construction and asserted in code; window 16
  confirmed appropriate given p99 = 33 and 4.4% padding. Exploration notebook
  `notebooks/01_data_exploration.ipynb` executed on this run.

---

## Phase 2 — baselines + Transformer architecture

### Run 003 — traditional ML baselines (HDFS_v1, block-level split)

- Date: 2026-12-04
- Command: `python -m src.training.train_baseline`
- Test set: 86,258 blocks, 2,525 anomalous (2.93%)
- Config:
  - Isolation Forest: 200 trees, `max_samples=1.0`, L1-normalized event
    frequencies (31 dims), fit on 390,756 normal training sessions,
    threshold = 99th percentile of validation-normal scores
  - TF-IDF + Logistic Regression: event ids with 1–2 grams, `min_df=5`,
    `sublinear_tf`, `class_weight=balanced`, 202 features
- Results (test):

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | Train time |
|---|---:|---:|---:|---:|---:|---:|
| Isolation Forest (unsupervised) | 0.683 | 0.756 | **0.718** | **0.852** | 0.994 | 32.8 s |
| TF-IDF + LogReg (supervised) | 0.947 | 1.000 | **0.973** | **0.998** | 1.000 | 16.4 s |

- Confusion matrices (test):
  - Isolation Forest: TN 82,848 / FP 885 / FN 616 / TP 1,909
  - TF-IDF + LogReg: TN 83,591 / FP 142 / FN 0 / TP 2,525
- Findings:
  - Raw counts are the wrong representation for Isolation Forest: PR-AUC
    0.055 raw vs 0.852 with L1-normalized frequencies; the default 256-sample
    subsample was also inadequate (0.056 vs 0.562 on raw counts).
  - TF-IDF + LR saturates (recall 1.0) because HDFS labels are rule-derived:
    failed blocks almost always contain exception templates. The supervised
    task is therefore easier than the unsupervised one; the Transformer's
    value must be judged on masked-event scoring (no labels) plus
    interpretability.
  - Both baselines use the identical block-level split; no overlap.

### Run 004 — Transformer architecture validation

- Date: 2026-12-04
- `PulseOpsTransformer` (embed 128, 4 heads, 2 layers, FFN 256, max_len 16):
  **275,231 parameters** (measured), forward pass on a real validation batch
  `[64, 16]` produces finite logits `[64, 16, 31]` and pooled `[64, 128]`.
- Unit tests cover: attention shapes, padding-key masking invariance, order
  sensitivity, masked pooling, gradient flow, parameter budget, over-length
  rejection (54 tests total, all passing).
- Training (masked-event objective) is Phase 3.
