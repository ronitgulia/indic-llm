"""
Indic LLM — Token Bucket Rate Limiter & API Key Authentication Middleware
========================================================================
Production security middleware for HTTP server endpoints:
  - TokenBucketRateLimiter : In-memory sliding token bucket with burst support
  - APIKeyAuth             : Constant-time Bearer token & X-API-Key validator
"""

from __future__ import annotations

import hmac
import math
import time
from dataclasses import dataclass
from threading import Lock
from typing import Dict, Optional, Set, Tuple


@dataclass
class RateLimitResult:
    allowed: bool
    limit: int
    remaining: int
    reset_after_seconds: float
    retry_after: int

    def headers(self) -> Dict[str, str]:
        reset_val = max(1, math.ceil(self.reset_after_seconds)) if self.reset_after_seconds > 0 else 0
        headers = {
            "RateLimit-Limit": str(self.limit),
            "RateLimit-Remaining": str(max(0, self.remaining)),
            "RateLimit-Reset": str(reset_val),
        }
        if not self.allowed:
            headers["Retry-After"] = str(self.retry_after)
        return headers


class TokenBucket:
    """Thread-safe single token bucket for one identity."""

    def __init__(self, capacity: float, refill_rate_per_sec: float):
        self.capacity = capacity
        self.refill_rate = refill_rate_per_sec
        self.tokens = capacity
        self.last_update = time.time()
        self.lock = Lock()

    def consume(self, amount: float = 1.0) -> Tuple[bool, float, float]:
        with self.lock:
            now = time.time()
            elapsed = max(0.0, now - self.last_update)
            self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)
            self.last_update = now

            if self.tokens >= amount:
                self.tokens -= amount
                return True, self.tokens, 0.0

            deficit = amount - self.tokens
            wait_time = deficit / self.refill_rate if self.refill_rate > 0 else 60.0
            return False, self.tokens, wait_time


class TokenBucketRateLimiter:
    """Multi-client token bucket rate limiter with stale key eviction."""

    def __init__(
        self,
        requests_per_minute: float = 60.0,
        burst: float = 10.0,
        max_buckets: int = 10_000,
    ):
        self.requests_per_minute = requests_per_minute
        self.capacity = burst
        self.refill_rate = requests_per_minute / 60.0
        self.max_buckets = max(1, max_buckets)
        self.buckets: Dict[str, TokenBucket] = {}
        self.lock = Lock()

    def check(self, client_id: str, cost: float = 1.0) -> RateLimitResult:
        with self.lock:
            if client_id not in self.buckets:
                if len(self.buckets) >= self.max_buckets:
                    oldest_key = min(self.buckets, key=lambda k: self.buckets[k].last_update)
                    del self.buckets[oldest_key]
                self.buckets[client_id] = TokenBucket(self.capacity, self.refill_rate)
            bucket = self.buckets[client_id]

        allowed, tokens_left, wait_time = bucket.consume(cost)
        remaining = int(tokens_left)
        limit = int(self.requests_per_minute)

        return RateLimitResult(
            allowed=allowed,
            limit=limit,
            remaining=remaining,
            reset_after_seconds=wait_time if not allowed else (self.capacity - tokens_left) / max(self.refill_rate, 1e-4),
            retry_after=max(1, math.ceil(wait_time)) if not allowed else 0,
        )

    def cleanup_stale_buckets(self, ttl_seconds: float = 3600.0) -> int:
        now = time.time()
        with self.lock:
            stale_keys = [
                k for k, b in self.buckets.items()
                if (now - b.last_update) > ttl_seconds
            ]
            for k in stale_keys:
                del self.buckets[k]
        return len(stale_keys)


class APIKeyAuthenticator:
    """Validates incoming authorization tokens using constant-time comparison."""

    def __init__(self, valid_keys: Optional[Set[str]] = None):
        self.valid_keys: Set[str] = set(valid_keys or set())

    def add_key(self, key: str) -> None:
        if key.strip():
            self.valid_keys.add(key.strip())

    def validate_key(self, candidate_key: Optional[str]) -> bool:
        if not self.valid_keys:
            # If no keys configured, authentication is disabled (allow all)
            return True
        if not candidate_key:
            return False

        candidate_bytes = candidate_key.strip().encode("utf-8")
        for valid in self.valid_keys:
            if hmac.compare_digest(candidate_bytes, valid.encode("utf-8")):
                return True
        return False

    def extract_bearer_token(self, headers: Dict[str, str]) -> Optional[str]:
        # 1. Check Authorization: Bearer <token>
        auth_header = headers.get("Authorization") or headers.get("authorization")
        if auth_header and auth_header.startswith("Bearer "):
            return auth_header[7:].strip()

        # 2. Check X-API-Key: <token>
        api_key = headers.get("X-API-Key") or headers.get("x-api-key")
        if api_key:
            return api_key.strip()

        return None
