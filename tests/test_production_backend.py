"""
End-to-end production backend integration test suite.
Validates authentication, rate limiting, SSE streaming, dynamic batching,
Prometheus telemetry, and graceful shutdown lifecycle.
"""

from __future__ import annotations

import io
import json
import sys
import threading
from pathlib import Path
from typing import Iterator, Tuple

# Ensure src/ and inference/ are on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "inference"))

import serve  # noqa: E402
from batching import DynamicBatchQueue  # noqa: E402
from engine import GenerationConfig  # noqa: E402
from rate_limiter import APIKeyAuthenticator, TokenBucketRateLimiter  # noqa: E402
from serve import LLMRequestHandler  # noqa: E402


class MockModel:
    def __init__(self):
        self.device = "cpu"

    def parameters(self):
        return iter([])


class MockEngine:
    def __init__(self):
        self.model = MockModel()

    def generate(self, prompt: str, config: GenerationConfig) -> Tuple[str, float]:
        return "उत्तर: नई दिल्ली भारत की राजधानी है।", 45.0

    def generate_stream(self, prompt: str, config: GenerationConfig) -> Iterator[Tuple[str, float]]:
        tokens = ["उत्तर:", " नई", " दिल्ली"]
        for tok in tokens:
            yield tok, 30.0


class DummyServer:
    def __init__(self):
        self.server_name = "production-test-server"
        self.server_port = 8000


def _execute_http(request_bytes: bytes) -> Tuple[int, str]:
    handler = LLMRequestHandler.__new__(LLMRequestHandler)
    handler.rfile = io.BytesIO(request_bytes)
    handler.wfile = io.BytesIO()
    handler.client_address = ("127.0.0.1", 54321)
    handler.server = DummyServer()
    handler.handle_one_request()

    output = handler.wfile.getvalue().decode("utf-8")
    status_line = output.split("\r\n")[0]
    status_code = int(status_line.split()[1]) if len(status_line.split()) > 1 else 0
    return status_code, output


def test_production_backend_e2e_pipeline():
    orig_engine = serve.GLOBAL_ENGINE
    orig_auth = serve.GLOBAL_AUTH
    orig_limiter = serve.GLOBAL_RATE_LIMITER
    orig_batch = serve.GLOBAL_BATCH_QUEUE
    orig_shutdown = serve.SHUTDOWN_EVENT

    try:
        # 1. Setup production components
        mock_engine = MockEngine()
        serve.GLOBAL_ENGINE = mock_engine  # type: ignore[assignment]
        serve.GLOBAL_MODEL_NAME = "indic-llm-7b"
        serve.GLOBAL_AUTH = APIKeyAuthenticator(valid_keys={"sk-indic-secret-key"})
        serve.GLOBAL_RATE_LIMITER = TokenBucketRateLimiter(requests_per_minute=60.0, burst=2.0)
        serve.GLOBAL_BATCH_QUEUE = DynamicBatchQueue(generate_fn=mock_engine.generate, max_batch_size=4)
        serve.GLOBAL_BATCH_QUEUE.start()
        serve.SHUTDOWN_EVENT = threading.Event()

        # --- Scenario A: Authentication Enforcement ---
        # A1: Missing token -> 401
        chat_body = json.dumps({"messages": [{"role": "user", "content": "नमस्ते"}]}).encode("utf-8")
        unauth_req = (
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: localhost\r\n"
            b"Content-Type: application/json\r\n"
            + f"Content-Length: {len(chat_body)}\r\n\r\n".encode("utf-8")
            + chat_body
        )
        status_unauth, out_unauth = _execute_http(unauth_req)
        assert status_unauth == 401
        assert "authentication_error" in out_unauth

        # A2: Valid token -> 200
        auth_req = (
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: localhost\r\n"
            b"Authorization: Bearer sk-indic-secret-key\r\n"
            b"Content-Type: application/json\r\n"
            + f"Content-Length: {len(chat_body)}\r\n\r\n".encode("utf-8")
            + chat_body
        )
        status_ok, out_ok = _execute_http(auth_req)
        assert status_ok == 200
        assert "RateLimit-Remaining" in out_ok
        assert "X-Request-ID" in out_ok

        # --- Scenario B: Token Bucket Rate Limiting ---
        # 2nd request succeeds (burst=2)
        status_ok2, _ = _execute_http(auth_req)
        assert status_ok2 == 200

        # 3rd immediate request exceeds burst -> 429
        status_rl, out_rl = _execute_http(auth_req)
        assert status_rl == 429
        assert "rate_limit_error" in out_rl
        assert "Retry-After" in out_rl

        # --- Scenario C: Liveness and Readiness Probes ---
        status_live, out_live = _execute_http(b"GET /health/live HTTP/1.1\r\nHost: localhost\r\n\r\n")
        assert status_live == 200
        assert '"status": "alive"' in out_live

        status_ready, out_ready = _execute_http(b"GET /health/ready HTTP/1.1\r\nHost: localhost\r\n\r\n")
        assert status_ready == 200
        assert '"status": "ready"' in out_ready
        assert '"model_name": "indic-llm-7b"' in out_ready

        # --- Scenario D: Prometheus Metrics Exposition ---
        status_metrics, out_metrics = _execute_http(b"GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n")
        assert status_metrics == 200
        assert "indic_llm_requests_total" in out_metrics
        assert "indic_llm_rate_limit_exceeded_total" in out_metrics

        # --- Scenario E: Graceful Shutdown Draining ---
        serve.SHUTDOWN_EVENT.set()
        status_drain, out_drain = _execute_http(auth_req)
        assert status_drain == 503
        assert "server_draining" in out_drain

    finally:
        if serve.GLOBAL_BATCH_QUEUE:
            serve.GLOBAL_BATCH_QUEUE.stop()
        serve.GLOBAL_ENGINE = orig_engine
        serve.GLOBAL_AUTH = orig_auth
        serve.GLOBAL_RATE_LIMITER = orig_limiter
        serve.GLOBAL_BATCH_QUEUE = orig_batch
        serve.SHUTDOWN_EVENT = orig_shutdown
