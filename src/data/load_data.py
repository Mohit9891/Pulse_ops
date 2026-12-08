"""Load HDFS_v1 structured artifacts and the HDFS_2k dev sample.

Handles the two file formats PulseOps consumes:

1. ``EventSequence.txt`` (full HDFS_v1, Zenodo 8196385) — one session per line:
       blk_-1608999687919863806 E5 E11 E16 ...
   Separator is whitespace (tab or space, both tolerated).

2. ``*.log_structured.csv`` (LogHub structured files, incl. the HDFS_2k dev
   sample) — columns: LineId, Date, Time, Pid, Level, Component, Content,
   EventId, EventTemplate. Sessions are rebuilt by grouping on the block id
   extracted from ``Content``.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.parse_logs import extract_block_id

EVENT_SEQUENCE_COLUMNS = ["block_id", "events"]
STRUCTURED_COLUMNS = [
    "LineId",
    "Date",
    "Time",
    "Pid",
    "Level",
    "Component",
    "Content",
    "EventId",
    "EventTemplate",
]


def load_event_sequences(path: str | Path) -> pd.DataFrame:
    """Load the full-dataset session file into a block-level DataFrame.

    Returns
    -------
    DataFrame with columns ``block_id`` (str) and ``events`` (list[str]).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Event sequence file not found: {path}. "
            "Download HDFS_v1 from Zenodo record 8196385 and place it in data/raw/."
        )

    records: list[tuple[str, list[str]]] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            tokens = line.split()
            block_id, events = tokens[0], tokens[1:]
            if not events:
                raise ValueError(
                    f"Line {line_no} in {path.name} has a block id but no events."
                )
            records.append((block_id, events))

    return pd.DataFrame(records, columns=EVENT_SEQUENCE_COLUMNS)


def _parse_feature_list(raw: str) -> list[str]:
    """Parse the LogParser ``Features`` cell: ``"[E5,E22,E5]"`` -> ["E5","E22","E5"].

    The list contains bare identifiers (not valid Python literals), so it is
    parsed textually — fast enough for 575K rows and robust to spacing.
    """
    text = str(raw).strip()
    if text.startswith("["):
        text = text[1:]
    if text.endswith("]"):
        text = text[:-1]
    return [tok.strip().strip("'\"") for tok in text.split(",") if tok.strip()]


def load_event_traces(path: str | Path) -> pd.DataFrame:
    """Load ``Event_traces.csv`` from the HDFS_v1 LogParser release.

    Columns: BlockId, Label(Success/Fail), Type, Features, TimeInterval, Latency.
    Only ``BlockId`` and ``Features`` are read (memory), returned as
    ``block_id`` and ``events`` (list[str], chronological order preserved).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Event traces file not found: {path}. Extract HDFS_v1.zip into data/raw/."
        )
    df = pd.read_csv(path, usecols=["BlockId", "Features"])
    df = df.rename(columns={"BlockId": "block_id"})
    df["events"] = df["Features"].map(_parse_feature_list)
    df = df[df["events"].map(len) > 0]
    return df[["block_id", "events"]].reset_index(drop=True)


def load_anomaly_labels(path: str | Path) -> pd.DataFrame:
    """Load block-level anomaly labels.

    Expected columns: ``BlockId`` and ``Label`` with values ``Normal``/``Anomaly``
    (LogParser release format). Returns a binary ``label`` column (1 = anomaly).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Anomaly label file not found: {path}. Place anomaly_label.csv in data/raw/."
        )
    df = pd.read_csv(path)
    lower = {c.lower(): c for c in df.columns}
    block_col = lower.get("blockid") or lower.get("block_id")
    label_col = lower.get("label")
    if block_col is None or label_col is None:
        raise ValueError(f"Expected 'BlockId' and 'Label' columns in {path.name}.")
    labels = df[[block_col, label_col]].rename(columns={block_col: "block_id", label_col: "label_raw"})
    labels["label"] = (
        labels["label_raw"].astype(str).str.strip().str.lower().eq("anomaly").astype(int)
    )
    return labels[["block_id", "label"]]


def load_structured_csv(path: str | Path, max_lines: int | None = None) -> pd.DataFrame:
    """Load a LogHub structured CSV (used for the HDFS_2k dev sample)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Structured CSV not found: {path}. See data/README.md for download."
        )
    df = pd.read_csv(path, nrows=max_lines) if max_lines else pd.read_csv(path)
    missing = [c for c in ("Content", "EventId") if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {missing}")
    df["block_id"] = df["Content"].astype(str).map(extract_block_id)
    return df


def sessions_from_structured(df: pd.DataFrame) -> pd.DataFrame:
    """Group a structured CSV into block-level sessions.

    Rows without a block id are counted and dropped (they are reported in the
    return value's ``skipped_rows`` attribute on the DataFrame).
    """
    total = len(df)
    valid = df[df["block_id"].notna()].copy()
    grouped = (
        valid.groupby("block_id", sort=False)
        .agg(events=("EventId", list))
        .reset_index()
        .rename(columns={"events": "events"})
    )
    grouped.attrs["skipped_rows"] = total - len(valid)
    return grouped
