# Methodology

## Task definition

Given a block session (an ordered sequence of log-event ids), decide whether the
session is **normal** or **anomalous**. Ground truth is the block-level label
from HDFS_v1. The unit of evaluation is the **block**, never an individual log
line.

## Baselines (Phase 2)

### B1 — Isolation Forest on event-frequency vectors

- Feature: **L1-normalized event frequencies** (31 dims; 29 effective). Raw
  counts are dominated by session length — measured on HDFS_v1, raw counts
  give PR-AUC 0.06 while normalization gives 0.85. This representation
  **discards order** — it is the baseline's deliberate weakness.
- Training: fit on **normal training sessions only** (unsupervised); anomalies
  are never seen. `max_samples=1.0` (all 402K normals; the default 256
  subsample scored PR-AUC 0.06 vs 0.56 for full-sample on raw counts).
- Score: `-score_samples(x)` (higher = more anomalous).
- Threshold: **99th percentile of validation-NORMAL scores**. Test labels are
  never used for calibration.

### B2 — TF-IDF + Logistic Regression

- Feature: TF-IDF over event-id tokens with 1–2-grams (`min_df=5`,
  `sublinear_tf=True`). Bigrams capture limited local ordering.
- Training: supervised on train sessions, `class_weight="balanced"` to counter
  the 1:33 imbalance.
- Output: probability of anomaly; threshold 0.5 (PR-AUC is threshold-free and
  is the headline metric).

### B3 — LSTM (optional comparison)

Embedding → LSTM → masked mean pooling → classification head. Implemented in
`src/models/lstm.py`; trained only after the Transformer pipeline is validated.

## Main model — custom Transformer encoder (Phase 2 architecture)

```
event ids [B,16] ─► Embedding(31,128, padding_idx=0)
                 ─► + learned positional embedding [16,128]
                 ─► Dropout(0.1)
                 ─► 2 × EncoderBlock
                      ├─ MultiHeadSelfAttention: Wq/Wk/Wv/Wo, H=4, dk=32
                      │    scores = QKᵀ/√32, padding-key mask, softmax, ×V
                      ├─ residual + LayerNorm
                      ├─ FFN 128→256→128, GELU
                      └─ residual + LayerNorm
                 ─► final LayerNorm
                 ─► Linear(128→31)  (masked-LM logits)
```

- Parameter count at project config: **275,231** (measured).
- Mask convention: 1 = real event, 0 = padding. Padding is masked out of
  attention keys, out of masked-mean pooling, and (Phase 3) out of the loss.
- Everything is implemented directly with `nn.Linear`, `softmax`, and
  `LayerNorm` — no `nn.TransformerEncoder` and no pretrained weights.

### Why post-norm blocks

The project plan's diagram places residual → LayerNorm after each sublayer
(post-norm). It is the original Transformer configuration; pre-norm is an
alternative that trains more stably at depth, unnecessary at 2 layers. The
choice is documented rather than silent.

## Fair comparison protocol

| Aspect | Baseline B1 | Baseline B2 | Transformer |
|---|---|---|---|
| Evaluation unit | block session | block session | block session (windows aggregated) |
| Same block-level split | yes | yes | yes |
| Anomaly threshold | val-normal p99 | 0.5 on probability | val-normal p99 (Phase 3) |
| PR-AUC reported | yes | yes | yes |

All models see exactly the same train/val/test block sets from `split.json`.

## Phase 3 — masked-event training and scoring

### Training objective

Only **normal** training windows are used (anomalies are never seen). For each
window, 15% of real events are replaced with `<MASK>`; the model predicts the
true event at those positions with cross-entropy:

```
L = - (1/|M|) * sum_{i in masked positions} log P(event_i | masked context)
```

Padding is excluded from the loss via `ignore_index=-100`. The training subset
is a fixed random 200K normal windows for 5 epochs (CPU budget); validation is
a fixed 20K normal-window subset. The checkpoint with the best validation loss
is kept.

### Scoring

At inference every real event is masked at once; the window score is the mean
NLL of the true events. Low score = the model expected this sequence; high
score = surprise. A block's score is the **max** over its windows, since an
anomaly anywhere in a session marks the block.

### Threshold

`threshold = p99 of validation-NORMAL block scores`. Test labels are never used
for calibration, matching the Isolation Forest protocol.

## Phase 3 — synthetic incident environment

HDFS has no incident-type or root-cause labels, so these tasks use a synthetic
microservice environment (`simulator/`), clearly separated from HDFS results.

- 5 services: `api-gateway`, `auth-service`, `order-service`,
  `payment-service`, `inventory-service`
- call graph: gateway → auth/order; order → payment/inventory
- 6 fault scenarios: network latency, DB pool exhaustion, memory leak, disk
  I/O saturation, auth failure storm, dependency timeout
- each fault has 2 plausible root services, so fault type does not determine
  the root; signature events are emitted mostly by the root, with leakage and
  occasional unrelated fault noise
- 7,200 incidents (1,200 per fault), split 70/15/15 stratified by fault type
- event vocabulary is separate from HDFS (119 synthetic event ids)

### Incident classifier

`PulseOpsTransformer` encoder (same architecture, separate vocabulary) +
masked mean pooling + `IncidentClassificationHead`. Trained end-to-end on the
6 fault classes with cross-entropy, early stopping on validation macro-F1.
Reported metrics: accuracy, macro-F1, per-class precision/recall/F1,
confusion matrix.

### Root-cause ranking

For each incident and fault type, every service gets

```
score = 0.65 * evidence + 0.25 * prior + 0.10 * graph

evidence = normalized sum of fault-lift weights for events emitted by service
prior    = P(service is root | fault type), learned from train incidents
graph    = 1 if related to a propagation emitter (upstream_5xx / timeout / 401)
```

Fault-lift weight = `max(0, log(P(token|fault) / P(token|all)))`, learned from
training incidents. Ranking is evaluated with the oracle fault type, with the
classifier's predicted fault type (end-to-end), and with the prior alone
(ablation). Metrics: Top-1, Top-3, MRR.

## Limitations

- HDFS anomalies are largely "block-level failure" patterns; frequency
  features are already strong on this dataset. The Transformer's benefit is
  expected to be modest in F1 and larger in *interpretability* (per-event
  surprise scores).
- Event ids are dataset-specific; cross-dataset transfer would require
  re-parsing and a new vocabulary.
- Root-cause analysis is evaluated only in the synthetic environment, never
  claimed from HDFS labels.
- The synthetic environment is deliberately small and rule-generated; its
  numbers demonstrate that the pipeline works, not real-world accuracy.
