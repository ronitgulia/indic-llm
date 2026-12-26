"""Unit tests for dataset schema inspector utility."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from check_fields import inspect_fields, main


def test_inspect_fields_success(tmp_path: Path):
    data_file = tmp_path / "test_sample.jsonl"
    records = [
        {"id": "1", "instruction": "नमस्ते", "output": "नमस्कार"},
        {"id": "2", "instruction": "भारत", "output": "देश"},
    ]
    with open(data_file, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    samples = inspect_fields(str(data_file), limit=2)
    assert len(samples) == 2
    assert "instruction" in samples[0]
    assert "output" in samples[0]


def test_inspect_fields_missing_file(tmp_path: Path):
    samples = inspect_fields(str(tmp_path / "non_existent.jsonl"))
    assert samples == []


def test_inspect_fields_cli(tmp_path: Path):
    data_file = tmp_path / "cli_sample.jsonl"
    with open(data_file, "w", encoding="utf-8") as f:
        f.write(json.dumps({"test": "value"}) + "\n")

    ret = main(["--input", str(data_file), "--limit", "1"])
    assert ret == 0


def test_inspect_fields_missing_file_returns_nonzero(tmp_path: Path):
    missing = tmp_path / "does_not_exist.jsonl"
    ret = main(["--input", str(missing), "--limit", "2"])
    assert ret == 1


def test_inspect_fields_handles_malformed_and_blank_lines(tmp_path: Path):
    data_file = tmp_path / "mixed.jsonl"
    data_file.write_text(
        "\n" + "{not valid json\n" + json.dumps({"instruction": "प्रश्न", "output": "उत्तर"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    samples = inspect_fields(str(data_file), limit=5)
    assert len(samples) == 1
    assert samples[0]["instruction"] == "प्रश्न"


def test_inspect_fields_rejects_directory_and_nonpositive_truncate(tmp_path: Path):
    import pytest

    assert inspect_fields(str(tmp_path)) == []
    assert main(["--input", str(tmp_path)]) == 1
    assert main(["--input", str(tmp_path / "x.jsonl"), "--truncate", "0"]) == 1
    with pytest.raises(ValueError, match="truncate_chars"):
        inspect_fields(str(tmp_path / "x.jsonl"), truncate_chars=0)

