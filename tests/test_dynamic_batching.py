"""
Unit tests for dynamic continuous request batching queue.
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

# Ensure inference/ on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "inference"))

from batching import DynamicBatchQueue  # noqa: E402


def test_batch_queue_single_request():
    def mock_generate(prompt: str, config: dict) -> tuple[str, float]:
        return f"Echo: {prompt}", 50.0

    queue = DynamicBatchQueue(generate_fn=mock_generate, max_batch_size=4, max_wait_ms=10.0)
    queue.start()
    try:
        text, speed = queue.submit("नमस्ते", config={})
        assert text == "Echo: नमस्ते"
        assert speed == 50.0
        assert queue.total_requests == 1
        assert queue.total_batches == 1
    finally:
        queue.stop()


def test_batch_queue_concurrent_aggregation():
    def mock_batch_generate(prompt: str, config: dict) -> tuple[str, float]:
        # Slight simulated inference work
        time.sleep(0.01)
        return f"Processed: {prompt}", 100.0

    queue = DynamicBatchQueue(generate_fn=mock_batch_generate, max_batch_size=8, max_wait_ms=25.0)
    queue.start()
    try:
        n_clients = 6
        prompts = [f"Prompt-{i}" for i in range(n_clients)]

        with ThreadPoolExecutor(max_workers=n_clients) as pool:
            futures = [pool.submit(queue.submit, p, {}) for p in prompts]
            results = [f.result(timeout=5.0) for f in futures]

        for i, (text, _) in enumerate(results):
            assert text == f"Processed: Prompt-{i}"

        assert queue.total_requests == n_clients
        # Concurrently submitted items should be batched together
        assert queue.total_batches < n_clients
        assert queue.average_batch_size > 1.0
    finally:
        queue.stop()


def test_batch_queue_shutdown_rejection():
    def dummy_gen(prompt: str, config: dict) -> tuple[str, float]:
        return "ok", 1.0

    queue = DynamicBatchQueue(generate_fn=dummy_gen, max_batch_size=2, max_wait_ms=5.0)
    queue.start()
    queue.stop()

    with pytest.raises(RuntimeError, match="shut down"):
        queue.submit("Should fail", config={})


def test_batch_queue_exception_propagation():
    def failing_gen(prompt: str, config: dict) -> tuple[str, float]:
        if "fail" in prompt:
            raise ValueError("Inference memory fault")
        return "success", 1.0

    queue = DynamicBatchQueue(generate_fn=failing_gen, max_batch_size=4, max_wait_ms=10.0)
    queue.start()
    try:
        with pytest.raises(ValueError, match="Inference memory fault"):
            queue.submit("please fail here", config={})
    finally:
        queue.stop()
