"""
Tests for TokenBucketRateLimiter and APIKeyAuthenticator middleware.
"""

import io
import sys
import time
from pathlib import Path

# Ensure inference/ and src/ on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "inference"))

import serve  # noqa: E402
from rate_limiter import APIKeyAuthenticator, TokenBucketRateLimiter  # noqa: E402
from serve import LLMRequestHandler  # noqa: E402


def test_api_key_authenticator_public_mode():
    auth = APIKeyAuthenticator()
    # When no keys configured, everything is permitted
    assert auth.validate_key(None) is True
    assert auth.validate_key("any-random-key") is True


def test_api_key_authenticator_secured_mode():
    auth = APIKeyAuthenticator(valid_keys={"sk-secret-test-key-1", "sk-secret-test-key-2"})
    assert auth.validate_key(None) is False
    assert auth.validate_key("") is False
    assert auth.validate_key("invalid-key") is False
    assert auth.validate_key("sk-secret-test-key-1") is True
    assert auth.validate_key("  sk-secret-test-key-2  ") is True


def test_api_key_authenticator_extract_token():
    auth = APIKeyAuthenticator()
    # Bearer in Authorization
    headers = {"Authorization": "Bearer test-token-123"}
    assert auth.extract_bearer_token(headers) == "test-token-123"

    # Lowercase authorization
    headers_lower = {"authorization": "Bearer lower-token"}
    assert auth.extract_bearer_token(headers_lower) == "lower-token"

    # X-API-Key
    headers_x = {"X-API-Key": "x-token-456"}
    assert auth.extract_bearer_token(headers_x) == "x-token-456"

    # Missing
    assert auth.extract_bearer_token({}) is None


def test_token_bucket_burst_and_refill():
    # 60 requests per minute = 1 request per second, burst capacity of 3
    limiter = TokenBucketRateLimiter(requests_per_minute=60.0, burst=3.0)

    # 3 immediate requests should succeed
    for _ in range(3):
        res = limiter.check("client-1")
        assert res.allowed is True

    # 4th immediate request should exceed burst capacity
    res4 = limiter.check("client-1")
    assert res4.allowed is False
    assert res4.retry_after >= 1
    assert "Retry-After" in res4.headers()

    # Sleep brief interval to allow refill of ~1 token
    time.sleep(1.05)
    res_after = limiter.check("client-1")
    assert res_after.allowed is True


def test_token_bucket_client_isolation():
    limiter = TokenBucketRateLimiter(requests_per_minute=60.0, burst=2.0)

    # Exhaust client A
    assert limiter.check("client-A").allowed is True
    assert limiter.check("client-A").allowed is True
    assert limiter.check("client-A").allowed is False

    # Client B should still have full burst available
    assert limiter.check("client-B").allowed is True
    assert limiter.check("client-B").allowed is True


def test_token_bucket_cleanup_stale_buckets():
    limiter = TokenBucketRateLimiter(requests_per_minute=60.0, burst=5.0)
    limiter.check("active-client")
    limiter.check("stale-client")

    # Manually backdate the stale client bucket
    limiter.buckets["stale-client"].last_update -= 4000.0

    evicted = limiter.cleanup_stale_buckets(ttl_seconds=3600.0)
    assert evicted == 1
    assert "stale-client" not in limiter.buckets
    assert "active-client" in limiter.buckets


class MockSocket:
    def makefile(self, mode="r", buffering=-1):
        if "w" in mode or "b" in mode:
            return io.BytesIO()
        return io.BytesIO()


class DummyServer:
    def __init__(self):
        self.server_name = "testserver"
        self.server_port = 8000


def test_http_request_handler_auth_and_rate_limit():
    original_auth = serve.GLOBAL_AUTH
    original_limiter = serve.GLOBAL_RATE_LIMITER
    try:
        # Require API Key
        serve.GLOBAL_AUTH = APIKeyAuthenticator(valid_keys={"test-secret-key"})
        serve.GLOBAL_RATE_LIMITER = TokenBucketRateLimiter(requests_per_minute=60.0, burst=1.0)

        # 1. Test unauthorized request
        unauth_req = b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n"
        handler = LLMRequestHandler.__new__(LLMRequestHandler)
        handler.rfile = io.BytesIO(unauth_req)
        handler.wfile = io.BytesIO()
        handler.client_address = ("127.0.0.1", 12345)
        handler.server = DummyServer()
        handler.handle_one_request()

        output = handler.wfile.getvalue().decode("utf-8")
        assert "401 Unauthorized" in output

        # 2. Test authorized request
        auth_req = (
            b"GET /v1/models HTTP/1.1\r\n"
            b"Host: localhost\r\n"
            b"Authorization: Bearer test-secret-key\r\n\r\n"
        )
        handler_auth = LLMRequestHandler.__new__(LLMRequestHandler)
        handler_auth.rfile = io.BytesIO(auth_req)
        handler_auth.wfile = io.BytesIO()
        handler_auth.client_address = ("127.0.0.1", 12345)
        handler_auth.server = DummyServer()
        handler_auth.handle_one_request()

        output_auth = handler_auth.wfile.getvalue().decode("utf-8")
        assert "200 OK" in output_auth
        assert "RateLimit-Limit" in output_auth

        # 3. Test rate limiting on 2nd immediate request with burst=1
        handler_rl = LLMRequestHandler.__new__(LLMRequestHandler)
        handler_rl.rfile = io.BytesIO(auth_req)
        handler_rl.wfile = io.BytesIO()
        handler_rl.client_address = ("127.0.0.1", 12345)
        handler_rl.server = DummyServer()
        handler_rl.handle_one_request()

        output_rl = handler_rl.wfile.getvalue().decode("utf-8")
        assert "429 Too Many Requests" in output_rl
        assert "Retry-After" in output_rl
    finally:
        serve.GLOBAL_AUTH = original_auth
        serve.GLOBAL_RATE_LIMITER = original_limiter


def test_token_bucket_evicts_oldest_when_max_buckets_reached():
    limiter = TokenBucketRateLimiter(requests_per_minute=60.0, burst=2.0, max_buckets=2)
    limiter.check("client-1")
    time.sleep(0.01)
    limiter.check("client-2")
    time.sleep(0.01)
    limiter.check("client-3")

    assert len(limiter.buckets) == 2
    assert "client-1" not in limiter.buckets
    assert "client-2" in limiter.buckets
    assert "client-3" in limiter.buckets


def test_rate_limit_retry_after_ceils_fractional_wait():
    limiter = TokenBucketRateLimiter(requests_per_minute=30.0, burst=1.0)
    assert limiter.check("c1").allowed is True
    denied = limiter.check("c1")
    assert denied.allowed is False
    # 30 rpm = 0.5 tokens/sec -> 1 token deficit takes ~2s, must not round down below 2
    assert denied.retry_after >= 2
