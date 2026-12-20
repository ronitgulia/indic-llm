"""
Unit tests for grammar-guided JSON constrained decoding and repair subsystem.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Ensure inference/ on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "inference"))

from constrained import JSONConstrainedDecoder, enforce_json_format  # noqa: E402


def test_is_valid_prefix_positive_cases():
    valid_prefixes = [
        "",
        "{",
        '{"name":',
        '{"name": "IndicLLM"',
        '{"languages": ["hindi", "marathi"',
        '{"nested": {"key": "val"',
        '{"text": "escaped \\"quotes\\" inside"',
    ]
    for prefix in valid_prefixes:
        assert JSONConstrainedDecoder.is_valid_prefix(prefix) is True, f"Failed for {prefix}"


def test_is_valid_prefix_negative_cases():
    invalid_prefixes = [
        "}",
        "]",
        '{"items": ]',
        '{"nested": }}',
    ]
    for prefix in invalid_prefixes:
        assert JSONConstrainedDecoder.is_valid_prefix(prefix) is False, f"Should be invalid: {prefix}"


def test_is_complete_json():
    assert JSONConstrainedDecoder.is_complete_json('{"key": "value"}') is True
    assert JSONConstrainedDecoder.is_complete_json('[1, 2, 3]') is True
    assert JSONConstrainedDecoder.is_complete_json('{"key": "incomplete') is False
    assert JSONConstrainedDecoder.is_complete_json("") is False


def test_clean_or_repair_markdown_fences():
    raw_markdown = '```json\n{"status": "success", "tokens": 42}\n```'
    repaired = JSONConstrainedDecoder.clean_or_repair_json(raw_markdown)
    parsed = json.loads(repaired)
    assert parsed["status"] == "success"
    assert parsed["tokens"] == 42


def test_clean_or_repair_trailing_commas():
    raw_commas = '{"a": 1, "b": [1, 2, 3,],}'
    repaired = JSONConstrainedDecoder.clean_or_repair_json(raw_commas)
    parsed = json.loads(repaired)
    assert parsed["a"] == 1
    assert parsed["b"] == [1, 2, 3]


def test_clean_or_repair_unclosed_structures():
    # Unclosed string and braces
    raw_unclosed = '{"model": "indic-llm", "output": "Partial response'
    repaired = JSONConstrainedDecoder.clean_or_repair_json(raw_unclosed)
    parsed = json.loads(repaired)
    assert parsed["model"] == "indic-llm"
    assert "Partial response" in parsed["output"]

    # Deeply nested unclosed structures
    raw_deep = '{"metadata": {"languages": ["hi", "ta"], "stats": {"count": 10'
    repaired_deep = JSONConstrainedDecoder.clean_or_repair_json(raw_deep)
    parsed_deep = json.loads(repaired_deep)
    assert parsed_deep["metadata"]["languages"] == ["hi", "ta"]
    assert parsed_deep["metadata"]["stats"]["count"] == 10


def test_enforce_json_format_directive():
    payload_json = {"response_format": {"type": "json_object"}}
    is_json, prompt = enforce_json_format(payload_json, "Tell me a fact")
    assert is_json is True
    assert "Important: Output MUST be a single valid JSON object" in prompt

    payload_default = {}
    is_json_def, prompt_def = enforce_json_format(payload_default, "Tell me a fact")
    assert is_json_def is False
    assert prompt_def == "Tell me a fact"


def test_clean_or_repair_drops_stray_closing_braces():
    raw_extra_brace = '{"status": "ok", "items": [1, 2]}}'
    repaired = JSONConstrainedDecoder.clean_or_repair_json(raw_extra_brace)
    assert json.loads(repaired) == {"status": "ok", "items": [1, 2]}
