# PulseOps data directory

Nothing in this directory is committed to git (see `.gitignore`).

## Layout

- `raw/` — HDFS_v1 downloaded from https://zenodo.org/records/8196385
  (LogParser release, 186 MB zip). After extraction:
  - `HDFS_v1/HDFS.log` — raw logs, 11.2M lines, 1.6 GB
  - `HDFS_v1/preprocessed/Event_traces.csv` — one session per row:
    `BlockId,Label,Type,Features(list of EventIds),TimeInterval,Latency`
  - `HDFS_v1/preprocessed/anomaly_label.csv` — `BlockId,Label` (`Normal`/`Anomaly`)
  - `HDFS_v1/preprocessed/HDFS.log_templates.csv` — `EventId,EventTemplate`
- `sample/` — `HDFS_2k` files from LogHub (github.com/logpai/loghub),
  used for fast local development and tests:
  - `HDFS_2k.log`, `HDFS_2k.log_structured.csv`, `HDFS_2k.log_templates.csv`
- `processed/` — pipeline outputs (generated, not committed):
  - `event_vocab.json`, `sequences.parquet`, `split.json`
  - `windows_ids.npy`, `windows_masks.npy`, `windows_meta.parquet`

## Attribution

HDFS logs from the LogHub project (He et al., logpai/loghub). Used for
research/educational purposes; not redistributed in this repository.
