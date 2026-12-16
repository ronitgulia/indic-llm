"""
Indic LLM — Dynamic Request Batching Queue Subsystem
====================================================
Continuous dynamic micro-batching for high-throughput serving:
  - Groups concurrent incoming prompt requests into dynamic batches
  - Uses sliding deadline window (max_wait_ms) to balance throughput vs latency
  - Thread-safe Future dispatch mechanism for concurrent HTTP worker threads
"""

from __future__ import annotations

import logging
import queue
import threading
import time
import uuid
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Tuple

log = logging.getLogger("batching")


@dataclass
class QueuedRequest:
    request_id: str
    prompt: str
    config: Any
    future: Future[Tuple[str, float]]
    submitted_at: float


class DynamicBatchQueue:
    """
    Thread-safe continuous micro-batching queue that aggregates concurrent
    requests over a small sliding window (max_wait_ms) to maximize GPU/CPU utilization.
    """

    def __init__(
        self,
        generate_fn: Callable[[str, Any], Tuple[str, float]],
        max_batch_size: int = 8,
        max_wait_ms: float = 15.0,
    ):
        if max_batch_size < 1:
            raise ValueError(f"max_batch_size must be >= 1, got {max_batch_size}")
        if max_wait_ms < 0:
            raise ValueError(f"max_wait_ms must be >= 0, got {max_wait_ms}")
        self.generate_fn = generate_fn
        self.max_batch_size = max_batch_size
        self.max_wait_sec = max_wait_ms / 1000.0

        self._queue: queue.Queue[QueuedRequest] = queue.Queue()
        self._shutdown_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        # Telemetry statistics
        self.total_requests = 0
        self.total_batches = 0

    def start(self) -> None:
        """Start the background micro-batch processing worker."""
        with self._lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return
            self._shutdown_event.clear()
            self._worker_thread = threading.Thread(
                target=self._batch_worker_loop,
                name="DynamicBatchWorker",
                daemon=True,
            )
            self._worker_thread.start()
            log.info(
                "DynamicBatchQueue worker started (max_batch_size=%d, max_wait=%.1fms)",
                self.max_batch_size,
                self.max_wait_sec * 1000.0,
            )

    def stop(self, timeout: float = 5.0) -> None:
        """Gracefully stop the background worker and reject pending work."""
        self._shutdown_event.set()
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=timeout)
        while True:
            try:
                pending = self._queue.get_nowait()
            except queue.Empty:
                break
            if not pending.future.done():
                pending.future.set_exception(RuntimeError("DynamicBatchQueue is shut down"))

    def submit(
        self,
        prompt: str,
        config: Any,
        timeout: float = 30.0,
    ) -> Tuple[str, float]:
        """
        Submit a request to the batching queue and block until completed or timed out.
        """
        if self._shutdown_event.is_set():
            raise RuntimeError("DynamicBatchQueue is shut down")

        future: Future[Tuple[str, float]] = Future()
        req = QueuedRequest(
            request_id=f"batch-{uuid.uuid4().hex[:8]}",
            prompt=prompt,
            config=config,
            future=future,
            submitted_at=time.time(),
        )

        self._queue.put(req)

        # Await completion
        return future.result(timeout=timeout)

    def _batch_worker_loop(self) -> None:
        """Main loop aggregating and executing micro-batches."""
        while not self._shutdown_event.is_set():
            try:
                # Wait for the first item
                first_req = self._queue.get(timeout=0.05)
            except queue.Empty:
                continue

            batch = [first_req]
            deadline = time.time() + self.max_wait_sec

            # Aggregate additional items up to max_batch_size or deadline
            while len(batch) < self.max_batch_size:
                remaining_time = deadline - time.time()
                if remaining_time <= 0:
                    break
                try:
                    next_req = self._queue.get(timeout=remaining_time)
                    batch.append(next_req)
                except queue.Empty:
                    break

            self._process_batch(batch)

    def _process_batch(self, batch: List[QueuedRequest]) -> None:
        """Execute inference for an aggregated batch of requests."""
        if not batch:
            return

        with self._lock:
            self.total_batches += 1
            self.total_requests += len(batch)

        for req in batch:
            try:
                result = self.generate_fn(req.prompt, req.config)
                if not req.future.done():
                    req.future.set_result(result)
            except Exception as exc:
                if not req.future.done():
                    req.future.set_exception(exc)

    @property
    def pending_count(self) -> int:
        return self._queue.qsize()

    @property
    def average_batch_size(self) -> float:
        with self._lock:
            if self.total_batches == 0:
                return 0.0
            return round(self.total_requests / self.total_batches, 2)
