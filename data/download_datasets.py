"""
Indic LLM — Dataset Download Utilities
======================================
Automates fetching and local caching of Indic pre-training and instruction datasets:
  - IITB English-Hindi Parallel Corpus (cfilt/iitb-english-hindi)
  - Indic-Instruct Dataset (ai4bharat/indic-instruct-data-v0.1)
  - Sangraha Hindi Monolingual Verified Corpus (ai4bharat/sangraha)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from typing import Any, Optional

try:
    from datasets import load_dataset  # type: ignore[import-not-found]
except ImportError:
    load_dataset = None  # type: ignore[assignment]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("download")


def _require_load_dataset() -> Any:
    if load_dataset is None:
        raise ImportError(
            "The 'datasets' package is required to download corpora: pip install datasets"
        )
    return load_dataset


def download_hindi_data(save_dir: str = "data/raw") -> str:
    """Download IITB English-Hindi parallel training corpus to JSONL."""
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "hindi_english_parallel.jsonl")
    tmp_path = f"{save_path}.tmp"

    log.info("Downloading IITB Hindi-English parallel corpus...")
    loader = _require_load_dataset()
    dataset = loader("cfilt/iitb-english-hindi", split="train")
    try:
        dataset.to_json(tmp_path, lines=True, force_ascii=False)
        if os.path.exists(tmp_path):
            os.replace(tmp_path, save_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
    log.info("Saved parallel dataset -> %s (%d samples)", save_path, len(dataset))
    return save_path


def download_indic_instruct(save_dir: str = "data/raw") -> str:
    """Download Indic instruction-tuning dataset to JSONL."""
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "indic_instruct_hi.jsonl")
    tmp_path = f"{save_path}.tmp"

    log.info("Downloading Indic instruct dataset (Anudesh)...")
    loader = _require_load_dataset()
    dataset = loader(
        "ai4bharat/indic-instruct-data-v0.1",
        "anudesh",
        split="hi",
    )
    try:
        dataset.to_json(tmp_path, lines=True, force_ascii=False)
        if os.path.exists(tmp_path):
            os.replace(tmp_path, save_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
    log.info("Saved instruct dataset -> %s (%d samples)", save_path, len(dataset))
    return save_path


def download_sangraha(save_dir: str = "data/raw", max_samples: int = 50000) -> str:
    """Stream and save verified Sangraha monolingual Hindi subset to JSONL atomically."""
    if max_samples <= 0:
        raise ValueError(f"max_samples must be positive, got {max_samples}")

    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "sangraha_hi.jsonl")
    tmp_path = f"{save_path}.tmp"

    log.info("Downloading Sangraha Hindi subset (max %d samples)...", max_samples)
    loader = _require_load_dataset()
    dataset = loader(
        "ai4bharat/sangraha",
        "verified",
        split="hin",
        streaming=True,
    )

    count = 0
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            for sample in dataset:
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")
                count += 1
                if count >= max_samples:
                    break
        os.replace(tmp_path, save_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise

    log.info("Saved Sangraha dataset -> %s (%d samples)", save_path, count)
    return save_path


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Download Indic LLM pre-training and instruction datasets")
    parser.add_argument("--save_dir", type=str, default="data/raw", help="Target directory for raw JSONL files")
    parser.add_argument(
        "--dataset",
        type=str,
        default="all",
        choices=["all", "hindi", "instruct", "sangraha"],
        help="Which dataset to download",
    )
    parser.add_argument("--limit", type=int, default=50000, help="Sample limit for streaming Sangraha download")
    args = parser.parse_args(argv)

    if args.limit <= 0:
        log.error("--limit must be positive, got %d", args.limit)
        return 1

    if args.dataset in ("all", "hindi"):
        download_hindi_data(args.save_dir)
    if args.dataset in ("all", "instruct"):
        download_indic_instruct(args.save_dir)
    if args.dataset in ("all", "sangraha"):
        download_sangraha(args.save_dir, max_samples=args.limit)
    log.info("Done! Datasets saved under %s", args.save_dir)
    return 0


if __name__ == "__main__":
    main()
