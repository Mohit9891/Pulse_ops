"""Tests for block-id extraction and Drain3 template mining."""
import pytest

from src.data.parse_logs import extract_block_id, parse_raw_logs, template_stats


class TestBlockIdExtraction:
    def test_positive_block_id(self):
        assert extract_block_id("PacketResponder blk_-1608999687919863806 ended") == "blk_-1608999687919863806"

    def test_negative_block_id(self):
        assert extract_block_id("blk_1234567890 Served block") == "blk_1234567890"

    def test_missing_block_id_returns_none(self):
        assert extract_block_id("Starting thread worker 3") is None

    def test_first_of_multiple(self):
        line = "copy blk_1 to blk_2"
        assert extract_block_id(line) == "blk_1"


class TestDrain3Parsing:
    def test_similar_lines_share_template(self, tmp_path):
        pytest.importorskip("drain3")
        from src.data.parse_logs import build_template_miner

        log = tmp_path / "mini.log"
        log.write_text(
            "\n".join(
                [
                    "081109 203519 148 INFO dfs.DataNode$PacketResponder blk_1 termination",
                    "081109 203520 149 INFO dfs.DataNode$PacketResponder blk_2 termination",
                    "081109 203521 150 INFO dfs.DataNode$PacketResponder blk_3 termination",
                ]
            ),
            encoding="utf-8",
        )
        miner = build_template_miner()
        records = list(parse_raw_logs(log, miner))
        stats = template_stats(iter(records))

        assert stats["lines"] == 3
        assert stats["blocks_found"] == 3
        assert stats["lines_without_block_id"] == 0
        # three near-identical lines must collapse to a single template
        assert len({r["template"] for r in records}) == 1
        assert "<*>" in records[0]["template"], records[0]["template"]

    def test_empty_file_is_fine(self, tmp_path):
        pytest.importorskip("drain3")
        from src.data.parse_logs import build_template_miner

        log = tmp_path / "empty.log"
        log.write_text("", encoding="utf-8")
        miner = build_template_miner()
        assert template_stats(parse_raw_logs(log, miner))["lines"] == 0
