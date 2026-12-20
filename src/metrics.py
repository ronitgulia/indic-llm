"""
Indic LLM — Prometheus Metrics Instrumentation Subsystem
=========================================================
Zero-dependency, thread-safe metrics collector implementing the
Prometheus text exposition format (version 0.0.4) for monitoring
request latencies, token generation throughput, active streams, and errors.
"""

from __future__ import annotations

import math
import time
from threading import Lock
from typing import Dict, List, Optional, Sequence, Tuple


def _escape_label_value(val: str) -> str:
    """Escape backslashes, double quotes, and newlines per Prometheus text format."""
    return val.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _format_labels(labels: Optional[Dict[str, str]]) -> str:
    """Format dictionary labels into Prometheus label string."""
    if not labels:
        return ""
    items = [f'{k}="{_escape_label_value(str(v))}"' for k, v in sorted(labels.items())]
    return "{" + ",".join(items) + "}"


class Counter:
    """Monotonically increasing cumulative metric counter."""

    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
        self._values: Dict[Tuple[Tuple[str, str], ...], float] = {}
        self._lock = Lock()

    def inc(self, amount: float = 1.0, labels: Optional[Dict[str, str]] = None) -> None:
        if math.isnan(amount) or amount < 0:
            raise ValueError("Counter increment amount must be a non-negative number")
        key = tuple(sorted(labels.items())) if labels else ()
        with self._lock:
            self._values[key] = self._values.get(key, 0.0) + amount

    def get(self, labels: Optional[Dict[str, str]] = None) -> float:
        key = tuple(sorted(labels.items())) if labels else ()
        with self._lock:
            return self._values.get(key, 0.0)

    def collect(self) -> List[str]:
        lines = [
            f"# HELP {self.name} {self.description}",
            f"# TYPE {self.name} counter",
        ]
        with self._lock:
            if not self._values:
                lines.append(f"{self.name} 0")
            for key, val in sorted(self._values.items()):
                label_str = _format_labels(dict(key))
                lines.append(f"{self.name}{label_str} {val}")
        return lines


class Gauge:
    """Metric that can arbitrarily go up or down."""

    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
        self._values: Dict[Tuple[Tuple[str, str], ...], float] = {}
        self._lock = Lock()

    def set(self, value: float, labels: Optional[Dict[str, str]] = None) -> None:
        if math.isnan(value):
            raise ValueError("Gauge value cannot be NaN")
        key = tuple(sorted(labels.items())) if labels else ()
        with self._lock:
            self._values[key] = float(value)

    def inc(self, amount: float = 1.0, labels: Optional[Dict[str, str]] = None) -> None:
        if math.isnan(amount):
            raise ValueError("Gauge increment cannot be NaN")
        key = tuple(sorted(labels.items())) if labels else ()
        with self._lock:
            self._values[key] = self._values.get(key, 0.0) + amount

    def dec(self, amount: float = 1.0, labels: Optional[Dict[str, str]] = None) -> None:
        if math.isnan(amount):
            raise ValueError("Gauge decrement cannot be NaN")
        key = tuple(sorted(labels.items())) if labels else ()
        with self._lock:
            self._values[key] = self._values.get(key, 0.0) - amount

    def get(self, labels: Optional[Dict[str, str]] = None) -> float:
        key = tuple(sorted(labels.items())) if labels else ()
        with self._lock:
            return self._values.get(key, 0.0)

    def collect(self) -> List[str]:
        lines = [
            f"# HELP {self.name} {self.description}",
            f"# TYPE {self.name} gauge",
        ]
        with self._lock:
            if not self._values:
                lines.append(f"{self.name} 0")
            for key, val in sorted(self._values.items()):
                label_str = _format_labels(dict(key))
                lines.append(f"{self.name}{label_str} {val}")
        return lines


class Histogram:
    """Samples observations into configurable cumulative buckets."""

    DEFAULT_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)

    def __init__(self, name: str, description: str, buckets: Optional[Sequence[float]] = None):
        self.name = name
        self.description = description
        self.buckets = tuple(sorted(buckets if buckets is not None else self.DEFAULT_BUCKETS))
        self._counts: Dict[Tuple[Tuple[str, str], ...], int] = {}
        self._sums: Dict[Tuple[Tuple[str, str], ...], float] = {}
        self._bucket_counts: Dict[Tuple[Tuple[str, str], ...], Dict[float, int]] = {}
        self._lock = Lock()

    def observe(self, value: float, labels: Optional[Dict[str, str]] = None) -> None:
        if math.isnan(value):
            raise ValueError("Histogram observation cannot be NaN")
        key = tuple(sorted(labels.items())) if labels else ()
        with self._lock:
            self._counts[key] = self._counts.get(key, 0) + 1
            self._sums[key] = self._sums.get(key, 0.0) + float(value)

            if key not in self._bucket_counts:
                self._bucket_counts[key] = {b: 0 for b in self.buckets}

            for b in self.buckets:
                if value <= b:
                    self._bucket_counts[key][b] += 1

    def collect(self) -> List[str]:
        lines = [
            f"# HELP {self.name} {self.description}",
            f"# TYPE {self.name} histogram",
        ]
        with self._lock:
            if not self._counts:
                # Emit default empty histogram
                for b in self.buckets:
                    lines.append(f'{self.name}_bucket{{le="{b}"}} 0')
                lines.append(f'{self.name}_bucket{{le="+Inf"}} 0')
                lines.append(f"{self.name}_sum 0.0")
                lines.append(f"{self.name}_count 0")
                return lines

            for key, count in sorted(self._counts.items()):
                base_labels = dict(key)
                b_map = self._bucket_counts[key]
                val_sum = self._sums[key]

                for b in self.buckets:
                    bl = dict(base_labels)
                    bl["le"] = str(b)
                    lines.append(f"{self.name}_bucket{_format_labels(bl)} {b_map[b]}")

                inf_labels = dict(base_labels)
                inf_labels["le"] = "+Inf"
                lines.append(f"{self.name}_bucket{_format_labels(inf_labels)} {count}")

                lines.append(f"{self.name}_sum{_format_labels(base_labels)} {val_sum}")
                lines.append(f"{self.name}_count{_format_labels(base_labels)} {count}")

        return lines


class MetricsCollector:
    """Central Prometheus registry and exporter for IndicLLM."""

    def __init__(self, prefix: str = "indic_llm"):
        self.prefix = prefix
        self.requests_total = Counter(
            f"{prefix}_requests_total",
            "Total number of HTTP requests processed by endpoint and status",
        )
        self.request_duration_seconds = Histogram(
            f"{prefix}_request_duration_seconds",
            "Histogram of request processing duration in seconds",
        )
        self.tokens_generated_total = Counter(
            f"{prefix}_tokens_generated_total",
            "Total number of output tokens generated by the inference engine",
        )
        self.active_requests = Gauge(
            f"{prefix}_active_requests",
            "Current number of concurrently running inference requests",
        )
        self.rate_limit_exceeded_total = Counter(
            f"{prefix}_rate_limit_exceeded_total",
            "Total count of requests rejected due to rate limits",
        )
        self.model_loaded = Gauge(
            f"{prefix}_model_loaded",
            "Boolean gauge indicating if model weights are loaded and active",
        )
        self.start_time = time.time()

    def render_prometheus(self) -> str:
        """Render all registered metrics to Prometheus text exposition format."""
        lines: List[str] = []
        for metric in (
            self.requests_total,
            self.request_duration_seconds,
            self.tokens_generated_total,
            self.active_requests,
            self.rate_limit_exceeded_total,
            self.model_loaded,
        ):
            lines.extend(metric.collect())
            lines.append("")  # Blank line separator between metric families
        return "\n".join(lines)


# Singleton global collector instance
GLOBAL_METRICS = MetricsCollector()
