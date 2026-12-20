"""Lightweight Python client SDK for Indic LLM API and Web UI services."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional


class IndicAPIError(RuntimeError):
    """Raised when an HTTP API endpoint returns an error response."""

    def __init__(self, status_code: int, message: str, payload: Optional[Dict[str, Any]] = None):
        self.status_code = status_code
        self.payload = payload or {}
        super().__init__(f"HTTP {status_code}: {message}")


class IndicLLMClient:
    """Client for querying Indic LLM HTTP serving and Playground endpoints."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        api_key: Optional[str] = None,
        timeout: float = 30.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def _build_headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        headers = {"User-Agent": "IndicLLMClient/1.0"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if extra:
            headers.update(extra)
        return headers

    def _request_json(
        self,
        path: str,
        method: str = "GET",
        payload: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"
        headers = self._build_headers(
            {"Content-Type": "application/json"} if payload is not None else None
        )
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            raw_err = exc.read().decode("utf-8", errors="replace") if hasattr(exc, "read") else ""
            try:
                err_payload = json.loads(raw_err) if raw_err else {}
            except json.JSONDecodeError:
                err_payload = {"raw": raw_err}
            msg = (
                err_payload.get("error", {}).get("message")
                if isinstance(err_payload.get("error"), dict)
                else str(err_payload.get("error") or exc.reason)
            )
            raise IndicAPIError(exc.code, msg, err_payload) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            reason = getattr(exc, "reason", str(exc))
            raise IndicAPIError(0, f"Connection error: {reason}") from exc

    def health(self) -> Dict[str, Any]:
        """Check Web UI server health status (/api/health)."""
        return self._request_json("/api/health", method="GET", timeout=min(5.0, self.timeout))

    def readiness(self) -> Dict[str, Any]:
        """Check inference server Kubernetes readiness probe (/health/ready)."""
        return self._request_json("/health/ready", method="GET", timeout=min(5.0, self.timeout))

    def list_models(self) -> Dict[str, Any]:
        """List available models from OpenAI-compatible /v1/models endpoint."""
        return self._request_json("/v1/models", method="GET")

    def chat_completions(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.8,
        max_tokens: int = 256,
        top_p: float = 0.92,
        response_format: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Send multi-turn chat completion request to /v1/chat/completions."""
        payload: Dict[str, Any] = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": top_p,
            "stream": False,
        }
        if model:
            payload["model"] = model
        if response_format:
            payload["response_format"] = response_format
        return self._request_json("/v1/chat/completions", method="POST", payload=payload)

    def completions(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: float = 0.8,
        max_tokens: int = 256,
        top_p: float = 0.92,
        stop: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Send raw completion request to OpenAI-compatible /v1/completions endpoint."""
        payload: Dict[str, Any] = {
            "prompt": prompt,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": top_p,
        }
        if model:
            payload["model"] = model
        if stop:
            payload["stop"] = stop
        return self._request_json("/v1/completions", method="POST", payload=payload)

    def generate(
        self,
        prompt: str,
        language: str = "hi",
        temperature: float = 0.7,
        enable_guardrails: bool = True,
        use_speculative: bool = False,
    ) -> Dict[str, Any]:
        """Request text completion from Web Playground /api/generate endpoint."""
        payload = {
            "prompt": prompt,
            "language": language,
            "temperature": temperature,
            "enable_guardrails": enable_guardrails,
            "use_speculative": use_speculative,
        }
        return self._request_json("/api/generate", method="POST", payload=payload, timeout=min(10.0, self.timeout))
