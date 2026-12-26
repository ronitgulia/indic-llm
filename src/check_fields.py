"""
Indic LLM — Dataset Schema Inspector
====================================
CLI utility to inspect record schema, top-level keys, and preview samples
from any JSONL corpus or instruction dataset.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, List, Optional


def inspect_fields(
    file_path: str,
    limit: int = 3,
    truncate_chars: int = 300,
) -> List[dict[str, Any]]:
    """
    Inspect JSONL dataset records and print schema details.

    Parameters
    ----------
    file_path      : Path to target JSONL file
    limit          : Maximum number of samples to inspect
    truncate_chars : Length limit for previewing formatted JSON

    Returns
    -------
    List of parsed sample dictionaries.
    """
    if limit <= 0:
        raise ValueError(f"limit must be >= 1, got {limit}")
    if truncate_chars <= 0:
        raise ValueError(f"truncate_chars must be >= 1, got {truncate_chars}")

    if not os.path.isfile(file_path):
        print(f"Error: dataset file not found: {file_path}", file=sys.stderr)
        return []

    samples: List[dict[str, Any]] = []
    malformed_lines = 0
    seen_keys: dict[str, int] = {}

    with open(file_path, "r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                sample = json.loads(line)
                if not isinstance(sample, dict):
                    malformed_lines += 1
                    print(f"Line {line_no}: Expected JSON object, got {type(sample).__name__}")
                    continue

                samples.append(sample)
                for key in sample.keys():
                    seen_keys[key] = seen_keys.get(key, 0) + 1

                formatted = json.dumps(sample, ensure_ascii=False, indent=2)
                if len(formatted) > truncate_chars:
                    formatted = formatted[:truncate_chars] + "..."
                print(f"Sample {len(samples)} (line {line_no}): {list(sample.keys())}")
                print(formatted)
                print("---")
            except Exception as e:
                malformed_lines += 1
                print(f"Line {line_no}: Failed to decode JSON ({e})")

            if len(samples) >= limit:
                break

    if not samples:
        print(f"Warning: no valid JSONL records found in {file_path}", file=sys.stderr)
    else:
        print(f"Schema summary ({len(samples)} inspected, {malformed_lines} malformed): {seen_keys}")

    return samples


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect JSONL dataset structure and schema fields")
    parser.add_argument(
        "--input",
        type=str,
        default="data/raw/indic_instruct_hi.jsonl",
        help="Path to JSONL dataset to inspect",
    )
    parser.add_argument("--limit", type=int, default=3, help="Number of records to inspect")
    parser.add_argument("--truncate", type=int, default=300, help="Max characters to preview")
    args = parser.parse_args(argv)

    if args.limit <= 0:
        print(f"Error: --limit must be positive, got {args.limit}", file=sys.stderr)
        return 1
    if args.truncate <= 0:
        print(f"Error: --truncate must be positive, got {args.truncate}", file=sys.stderr)
        return 1

    results = inspect_fields(args.input, limit=args.limit, truncate_chars=args.truncate)
    return 0 if results else 1


if __name__ == "__main__":
    sys.exit(main())
