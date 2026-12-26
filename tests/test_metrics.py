"""
Unit tests for Prometheus metrics instrumentation and enterprise health probes.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest

# Ensure src/ and inference/ on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "inference"))

import serve  # noqa: E402
from health import HealthChecker  # noqa: E402
from serve import LLMRequestHandler  # noqa: E402

from metrics import Counter, Gauge, Histogram, MetricsCollector  # noqa: E402


def test_counter_monotonicity_and_labels():
    counter = Counter("test_counter", "Test counter description")
    assert counter.get() == 0.0

    counter.inc(1.0)
    counter.inc(2.5)
    assert counter.get() == 3.5

    counter.inc(1.0, labels={"status": "200", "method": "POST"})
    assert counter.get({"status": "200", "method": "POST"}) == 1.0

    with pytest.raises(ValueError):
        counter.inc(-1.0)

    lines = counter.collect()
    assert "# HELP test_counter Test counter description" in lines
    assert "# TYPE test_counter counter" in lines
    assert any('test_counter{method="POST",status="200"} 1.0' in line for line in lines)


def test_gauge_increment_decrement_set():
    gauge = Gauge("test_gauge", "Test gauge description")
    gauge.set(10.0)
    assert gauge.get() == 10.0

    gauge.inc(5.0)
    assert gauge.get() == 15.0

    gauge.dec(3.0)
    assert gauge.get() == 12.0

    gauge.set(42.0, labels={"worker": "1"})
    assert gauge.get({"worker": "1"}) == 42.0

    lines = gauge.collect()
    assert "# TYPE test_gauge gauge" in lines
    assert any('test_gauge{worker="1"} 42.0' in line for line in lines)


def test_histogram_buckets_and_summary():
    hist = Histogram("test_lat", "Latency in seconds", buckets=[0.01, 0.05, 0.1, 0.5])
    hist.observe(0.02)
    hist.observe(0.08)
    hist.observe(0.6)

    lines = hist.collect()
    assert "# TYPE test_lat histogram" in lines
    assert any('test_lat_bucket{le="0.01"} 0' in line for line in lines)
    assert any('test_lat_bucket{le="0.05"} 1' in line for line in lines)
    assert any('test_lat_bucket{le="0.1"} 2' in line for line in lines)
    assert any('test_lat_bucket{le="0.5"} 2' in line for line in lines)
    assert any('test_lat_bucket{le="+Inf"} 3' in line for line in lines)
    assert any("test_lat_count 3" in line for line in lines)


def test_metrics_collector_render_prometheus():
    collector = MetricsCollector(prefix="indic_test")
    collector.requests_total.inc(1.0, {"endpoint": "/v1/chat/completions"})
    collector.model_loaded.set(1.0, {"model": "test-model"})

    rendered = collector.render_prometheus()
    assert "# HELP indic_test_requests_total" in rendered
    assert "# TYPE indic_test_requests_total counter" in rendered
    assert 'indic_test_requests_total{endpoint="/v1/chat/completions"} 1.0' in rendered
    assert "# HELP indic_test_model_loaded" in rendered
    assert 'indic_test_model_loaded{model="test-model"} 1.0' in rendered


def test_health_checker_probes():
    checker = HealthChecker()

    # Liveness probe
    live = checker.check_liveness()
    assert live["status"] == "alive"
    assert live["uptime_seconds"] >= 0.0
    assert "pid" in live

    # Readiness probe without engine
    ready_false, details_false = checker.check_readiness(None, "test-model")
    assert ready_false is False
    assert details_false["status"] == "not_ready"

    # Readiness probe with mock engine
    class MockEngine:
        def __init__(self):
            self.model = object()

    ready_true, details_true = checker.check_readiness(MockEngine(), "test-model")
    assert ready_true is True
    assert details_true["status"] == "ready"
    assert details_true["model_name"] == "test-model"


class DummyServer:
    def __init__(self):
        self.server_name = "testserver"
        self.server_port = 8000


def test_http_health_and_metrics_endpoints():
    # 1. Test /health/live
    live_req = b"GET /health/live HTTP/1.1\r\nHost: localhost\r\n\r\n"
    handler_live = LLMRequestHandler.__new__(LLMRequestHandler)
    handler_live.rfile = io.BytesIO(live_req)
    handler_live.wfile = io.BytesIO()
    handler_live.client_address = ("127.0.0.1", 12345)
    handler_live.server = DummyServer()
    handler_live.handle_one_request()

    out_live = handler_live.wfile.getvalue().decode("utf-8")
    assert "200 OK" in out_live
    assert '"status": "alive"' in out_live

    # 2. Test /health/ready without engine -> 503
    orig_engine = serve.GLOBAL_ENGINE
    try:
        serve.GLOBAL_ENGINE = None
        ready_req = b"GET /health/ready HTTP/1.1\r\nHost: localhost\r\n\r\n"
        handler_ready = LLMRequestHandler.__new__(LLMRequestHandler)
        handler_ready.rfile = io.BytesIO(ready_req)
        handler_ready.wfile = io.BytesIO()
        handler_ready.client_address = ("127.0.0.1", 12345)
        handler_ready.server = DummyServer()
        handler_ready.handle_one_request()

        out_ready = handler_ready.wfile.getvalue().decode("utf-8")
        assert "503 Service Unavailable" in out_ready
        assert '"status": "not_ready"' in out_ready

        # 3. Test /metrics endpoint -> 200 with text/plain
        metrics_req = b"GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n"
        handler_metrics = LLMRequestHandler.__new__(LLMRequestHandler)
        handler_metrics.rfile = io.BytesIO(metrics_req)
        handler_metrics.wfile = io.BytesIO()
        handler_metrics.client_address = ("127.0.0.1", 12345)
        handler_metrics.server = DummyServer()
        handler_metrics.handle_one_request()

        out_metrics = handler_metrics.wfile.getvalue().decode("utf-8")
        assert "200 OK" in out_metrics
        assert "text/plain" in out_metrics
        assert "indic_llm_requests_total" in out_metrics
    finally:
        serve.GLOBAL_ENGINE = orig_engine


def test_prometheus_label_escaping_and_nan_guards():
    counter = Counter("escaped_total", "Escaped labels")
    counter.inc(1.0, labels={"msg": 'a "quoted"\nline\\end'})
    rendered = "\n".join(counter.collect())
    assert r'msg="a \"quoted\"\nline\\end"' in rendered

    with pytest.raises(ValueError):
        counter.inc(float("nan"))

    gauge = Gauge("nan_gauge", "Gauge")
    with pytest.raises(ValueError):
        gauge.set(float("nan"))

    hist = Histogram("nan_hist", "Hist")
    with pytest.raises(ValueError):
        hist.observe(float("nan"))


def test_health_readiness_checks_tokenizer_and_reports_device():
    checker = HealthChecker()

    class NoTokenizerEngine:
        model = object()
        tokenizer = None

    ok, details = checker.check_readiness(NoTokenizerEngine(), "indic-1")
    assert ok is False
    assert "Tokenizer" in details["reason"]

    class ReadyEngine:
        model = object()
        tokenizer = object()
        device = "cpu"

    ok2, details2 = checker.check_readiness(ReadyEngine(), "indic-1")
    assert ok2 is True
    assert details2["device"] == "cpu"
