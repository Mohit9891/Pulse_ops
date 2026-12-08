"""Raw-log parsing: block-id extraction and Drain3 template mining.

Two responsibilities, kept independent so each is unit-testable:

- ``extract_block_id`` — pull ``blk_-<number>`` identifiers out of a raw line.
- ``parse_raw_logs`` — stream a raw log file through Drain3 and yield records
  with the extracted template and block id. Drain3 state can be persisted so
  the exact parser (and its event vocabulary) can be reproduced at inference
  time (plan Section 20).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterator

# HDFS block ids look like: blk_-1608999687919863806  /  blk_123456789
BLOCK_ID_RE = re.compile(r"blk_-?\d+")
# digits -> <*> before Drain: timestamps/pids/blocks otherwise branch the
# Drain tree apart (token 2 of an HDFS line is a timestamp) and similar
# lines never get compared. Block ids are extracted from the ORIGINAL line.
DIGITS_RE = re.compile(r"\d+")


def extract_block_id(line: str) -> str | None:
    """Return the first block id found in a log line, or None.

    HDFS lines contain exactly one block id; if a malformed line somehow
    contains more, the first occurrence is used deterministically.
    """
    match = BLOCK_ID_RE.search(line)
    return match.group(0) if match else None


def build_template_miner(state_path: str | Path | None = None):
    """Create a Drain3 TemplateMiner, optionally restored from saved state."""
    from drain3 import TemplateMiner
    from drain3.template_miner_config import TemplateMinerConfig

    config = TemplateMinerConfig()
    config.drain_sim_th = 0.4
    config.drain_depth = 4
    config.drain_extra_whitespace = True
    miner = TemplateMiner(config=config)
    if state_path is not None and Path(state_path).exists():
        with open(state_path, "rb") as f:
            miner.load_state(f.read())
    return miner


def save_template_miner(miner, state_path: str | Path) -> None:
    """Persist Drain3 state so training-time parsing is reproducible."""
    Path(state_path).parent.mkdir(parents=True, exist_ok=True)
    with open(state_path, "wb") as f:
        f.write(miner.save_state())


def parse_raw_logs(
    path: str | Path,
    miner,
    chunk_lines: int = 100_000,
    max_lines: int | None = None,
    normalize_digits: bool = True,
) -> Iterator[dict]:
    """Stream raw log lines through Drain3.

    Yields dicts with: line_no, block_id (may be None), template, template_id.
    Memory stays flat: Drain3 holds only the template tree, never the lines.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Raw log file not found: {path}")

    template_to_id: dict[str, int] = {}
    line_no = 0
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line_no += 1
            if max_lines is not None and line_no > max_lines:
                break
            line = raw.rstrip("\n")
            block_id = extract_block_id(line)
            if normalize_digits:
                line = DIGITS_RE.sub("<*>", line)
            result = miner.add_log_message(line)
            template = result.get("template_mutable") or line
            if template not in template_to_id:
                template_to_id[template] = len(template_to_id) + 1  # E-style ids start at 1
            yield {
                "line_no": line_no,
                "block_id": block_id,
                "template": template,
                "template_id": template_to_id[template],
            }


def build_template_map(miner, path: str | Path) -> dict[str, int]:
    """Return {template_text: template_id} for every cluster Drain3 learned."""
    mapping: dict[str, int] = {}
    for cluster in miner.drain.clusters:
        mapping[cluster.get_template()] = int(cluster.cluster_id)
    return mapping


def template_stats(records: Iterator[dict]) -> dict:
    """Summarize a parsed stream: how many lines, blocks and templates."""
    lines = no_block = 0
    blocks: set[str] = set()
    templates: set[int] = set()
    for rec in records:
        lines += 1
        if rec["block_id"] is None:
            no_block += 1
        else:
            blocks.add(rec["block_id"])
        templates.add(rec["template_id"])
    return {
        "lines": lines,
        "blocks_found": len(blocks),
        "lines_without_block_id": no_block,
        "templates": len(templates),
    }
