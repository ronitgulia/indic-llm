"""
Indic LLM — Lightweight HTTP API Server
=========================================
OpenAI-compatible HTTP serving endpoint for IndicLLM:
  - POST /v1/chat/completions : Streaming (SSE) and batch chat completions
  - POST /v1/completions      : Raw prompt completions
  - GET  /v1/models           : Model metadata
  - GET  /health              : Health check endpoint

Zero external server dependencies required (uses standard library ThreadingHTTPServer).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import signal
import sys
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import sentencepiece as spm
import torch

# Ensure src/ and inference/ are importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from model import IndicLLM, ModelConfig
except ImportError:
    from src.model import IndicLLM, ModelConfig  # type: ignore[no-redef]

from batching import DynamicBatchQueue
from chat import load_model
from constrained import JSONConstrainedDecoder, enforce_json_format
from engine import GenerationConfig, InferenceEngine
from health import GLOBAL_HEALTH
from rate_limiter import APIKeyAuthenticator, RateLimitResult, TokenBucketRateLimiter
from safety_middleware import SafetyMiddleware

from metrics import GLOBAL_METRICS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("serve")

GLOBAL_ENGINE: Optional[InferenceEngine] = None
GLOBAL_MODEL_NAME: str = "indic-llm-base"
GLOBAL_AUTH = APIKeyAuthenticator()
GLOBAL_RATE_LIMITER = TokenBucketRateLimiter(requests_per_minute=120.0, burst=20.0)
GLOBAL_BATCH_QUEUE: Optional[DynamicBatchQueue] = None
GLOBAL_SAFETY: Optional[SafetyMiddleware] = None
SHUTDOWN_EVENT = threading.Event()
MAX_REQUEST_BODY_BYTES: int = 1_048_576  # 1 MiB guard against oversized payloads


def format_chat_messages(messages: List[Dict[str, str]]) -> str:
    """Format a multi-turn chat history into standard Indic [INST] format."""
    system_prompt = None
    formatted_turns: List[str] = []

    for m in messages:
        role = m.get("role", "")
        content = m.get("content", "").strip()
        if role == "system":
            system_prompt = content
        elif role == "user":
            if not formatted_turns and system_prompt:
                formatted_turns.append(f"[INST] <<SYS>>\n{system_prompt}\n<</SYS>>\n\n{content} [/INST]")
            else:
                formatted_turns.append(f"[INST] {content} [/INST]")
        elif role == "assistant":
            formatted_turns.append(f"{content} </s>")

    return " ".join(formatted_turns)


class LLMRequestHandler(BaseHTTPRequestHandler):
    """Handles OpenAI-compatible HTTP requests for IndicLLM."""

    server_version = "IndicLLMServer/1.0"

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header(
            "Access-Control-Allow-Headers", "Content-Type, Authorization, X-Request-ID, X-API-Key"
        )
        self.send_header(
            "Access-Control-Expose-Headers",
            "X-Request-ID, RateLimit-Limit, RateLimit-Remaining, RateLimit-Reset, Retry-After",
        )

    def _respond_json(
        self,
        status: HTTPStatus,
        data: Dict[str, Any],
        req_id: Optional[str] = None,
        rate_limit: Optional[RateLimitResult] = None,
    ) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        if req_id:
            self.send_header("X-Request-ID", req_id)
        rl = rate_limit or getattr(self, "_last_rate_limit", None)
        if rl:
            for k, v in rl.headers().items():
                self.send_header(k, v)
        self._send_cors_headers()
        self.end_headers()
        self.wfile.write(raw)

    def _check_auth(self) -> bool:
        if not GLOBAL_AUTH.valid_keys:
            return True
        token = GLOBAL_AUTH.extract_bearer_token(dict(self.headers))
        if not GLOBAL_AUTH.validate_key(token):
            self._respond_json(
                HTTPStatus.UNAUTHORIZED,
                {"error": {"message": "Unauthorized: invalid or missing API key", "type": "authentication_error"}},
            )
            return False
        return True

    def _check_rate_limit(self) -> bool:
        token = GLOBAL_AUTH.extract_bearer_token(dict(self.headers))
        client_id = token if token else self.client_address[0]
        result = GLOBAL_RATE_LIMITER.check(client_id)
        self._last_rate_limit = result
        if not result.allowed:
            GLOBAL_METRICS.rate_limit_exceeded_total.inc(1.0, {"client": client_id})
            self._respond_json(
                HTTPStatus.TOO_MANY_REQUESTS,
                {
                    "error": {
                        "message": f"Rate limit exceeded. Try again in {result.retry_after} seconds.",
                        "type": "rate_limit_error",
                    }
                },
                rate_limit=result,
            )
            return False
        return True

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_cors_headers()
        self.end_headers()

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in ("/health", "/health/live"):
            self._respond_json(HTTPStatus.OK, GLOBAL_HEALTH.check_liveness())
            return

        if SHUTDOWN_EVENT.is_set():
            self._respond_json(
                HTTPStatus.SERVICE_UNAVAILABLE,
                {"error": {"message": "Server is shutting down; rejecting new traffic", "type": "server_draining"}},
            )
            return

        if path == "/health/ready":
            is_ready, details = GLOBAL_HEALTH.check_readiness(GLOBAL_ENGINE, GLOBAL_MODEL_NAME)
            status = HTTPStatus.OK if is_ready else HTTPStatus.SERVICE_UNAVAILABLE
            self._respond_json(status, details)
            return
        elif path == "/metrics":
            output = GLOBAL_METRICS.render_prometheus().encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(output)))
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(output)
            return

        if not self._check_auth() or not self._check_rate_limit():
            return

        if path in ("/v1/models", "/models"):
            self._respond_json(
                HTTPStatus.OK,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": GLOBAL_MODEL_NAME,
                            "object": "model",
                            "created": int(time.time()),
                            "owned_by": "indic-llm",
                        }
                    ],
                },
            )
        else:
            self._respond_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found"})

    def do_POST(self) -> None:
        if SHUTDOWN_EVENT.is_set():
            self._respond_json(
                HTTPStatus.SERVICE_UNAVAILABLE,
                {"error": {"message": "Server is shutting down; rejecting new traffic", "type": "server_draining"}},
            )
            return

        if not self._check_auth() or not self._check_rate_limit():
            return

        if GLOBAL_ENGINE is None:
            self._respond_json(
                HTTPStatus.SERVICE_UNAVAILABLE,
                {"error": "Model engine is not initialized"},
            )
            return

        raw_len = self.headers.get("Content-Length", "0")
        try:
            content_length = int(raw_len)
        except ValueError:
            self._respond_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length header"})
            return

        if content_length <= 0:
            self._respond_json(
                HTTPStatus.BAD_REQUEST, {"error": "Empty request body"}
            )
            return

        if content_length > MAX_REQUEST_BODY_BYTES:
            self._respond_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                {"error": f"Request body exceeds {MAX_REQUEST_BODY_BYTES} byte limit"},
            )
            return

        raw_bytes = self.rfile.read(content_length)
        if len(raw_bytes) < content_length:
            self._respond_json(
                HTTPStatus.BAD_REQUEST, {"error": "Incomplete request body"}
            )
            return

        try:
            body = raw_bytes.decode("utf-8")
            payload = json.loads(body)
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._respond_json(
                HTTPStatus.BAD_REQUEST, {"error": "Malformed JSON or non-UTF-8 payload"}
            )
            return

        if not isinstance(payload, dict):
            self._respond_json(
                HTTPStatus.BAD_REQUEST, {"error": "Request JSON body must be an object"}
            )
            return

        path = urlparse(self.path).path
        if path == "/v1/chat/completions":
            self._handle_chat_completions(payload)
        elif path == "/v1/completions":
            self._handle_text_completions(payload)
        else:
            self._respond_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found"})

    def _extract_gen_config(self, payload: Dict[str, Any]) -> GenerationConfig:
        raw_max_tokens = payload.get("max_tokens")
        max_new_tokens = 256 if raw_max_tokens is None else int(raw_max_tokens)
        if max_new_tokens < 1:
            raise ValueError("'max_tokens' must be >= 1")

        raw_temp = payload.get("temperature")
        temperature = 0.8 if raw_temp is None else float(raw_temp)
        if not math.isfinite(temperature) or temperature < 0.0:
            raise ValueError("'temperature' must be finite and >= 0.0")

        raw_top_p = payload.get("top_p")
        top_p = 0.92 if raw_top_p is None else float(raw_top_p)
        if not math.isfinite(top_p) or not (0.0 < top_p <= 1.0):
            raise ValueError("'top_p' must be in (0.0, 1.0]")

        raw_top_k = payload.get("top_k")
        top_k = 50 if raw_top_k is None else int(raw_top_k)
        if top_k < 0:
            raise ValueError("'top_k' must be >= 0")

        raw_rep = payload.get("repetition_penalty")
        repetition_penalty = 1.15 if raw_rep is None else float(raw_rep)
        if not math.isfinite(repetition_penalty) or repetition_penalty <= 0.0:
            raise ValueError("'repetition_penalty' must be finite and > 0.0")

        raw_stop = payload.get("stop")
        if raw_stop is None:
            stop_sequences: List[str] = []
        elif isinstance(raw_stop, list):
            stop_sequences = [str(s) for s in raw_stop if s is not None]
        else:
            stop_sequences = [str(raw_stop)] if raw_stop else []

        return GenerationConfig(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            stop_sequences=stop_sequences,
        )

    def _handle_chat_completions(self, payload: Dict[str, Any]) -> None:
        messages = payload.get("messages", [])
        if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
            self._respond_json(
                HTTPStatus.BAD_REQUEST, {"error": "Missing or invalid 'messages' list in request"}
            )
            return

        if GLOBAL_SAFETY is not None and GLOBAL_SAFETY.enabled:
            verdict = GLOBAL_SAFETY.inspect_messages(messages)
            if not verdict.allowed:
                self._respond_json(HTTPStatus.BAD_REQUEST, verdict.to_error_payload())
                return
            messages = verdict.sanitized_messages

        # Format full multi-turn conversation history preserving prior turns
        prompt = format_chat_messages(messages)
        if not prompt.strip():
            self._respond_json(
                HTTPStatus.BAD_REQUEST, {"error": "At least one user message is required in 'messages'"}
            )
            return

        is_json_mode, prompt = enforce_json_format(payload, prompt)
        try:
            config = self._extract_gen_config(payload)
        except (TypeError, ValueError) as exc:
            self._respond_json(
                HTTPStatus.BAD_REQUEST,
                {"error": {"message": f"Invalid generation parameter: {exc}", "type": "invalid_request_error"}},
            )
            return
        req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        stream = bool(payload.get("stream", False))
        start_time = time.time()
        GLOBAL_METRICS.active_requests.inc(1.0, {"endpoint": "/v1/chat/completions"})
        try:
            stream_completed = True
            if stream:
                stream_completed = self._stream_chat_response(req_id, created, prompt, config)
            else:
                assert GLOBAL_ENGINE is not None
                if GLOBAL_BATCH_QUEUE is not None:
                    text, _ = GLOBAL_BATCH_QUEUE.submit(prompt, config)
                else:
                    text, _ = GLOBAL_ENGINE.generate(prompt, config)

                content = text.strip()
                if is_json_mode:
                    content = JSONConstrainedDecoder.clean_or_repair_json(content)
                elif GLOBAL_SAFETY is not None and GLOBAL_SAFETY.enabled:
                    content = GLOBAL_SAFETY.sanitize_output(content).sanitized_text

                prompt_toks = len(prompt.split())
                comp_toks = len(content.split())
                resp = {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": GLOBAL_MODEL_NAME,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_toks,
                        "completion_tokens": comp_toks,
                        "total_tokens": prompt_toks + comp_toks,
                    },
                }
                GLOBAL_METRICS.tokens_generated_total.inc(
                    float(comp_toks), {"model": GLOBAL_MODEL_NAME}
                )
                self._respond_json(HTTPStatus.OK, resp, req_id=req_id)
            elapsed = time.time() - start_time
            GLOBAL_METRICS.request_duration_seconds.observe(
                elapsed, {"endpoint": "/v1/chat/completions"}
            )
            GLOBAL_METRICS.requests_total.inc(
                1.0,
                {"endpoint": "/v1/chat/completions", "method": "POST", "status": "200" if stream_completed else "499"},
            )
        except Exception as exc:
            log.exception("Unhandled error during chat completion %s", req_id)
            GLOBAL_METRICS.requests_total.inc(
                1.0,
                {"endpoint": "/v1/chat/completions", "method": "POST", "status": "500"},
            )
            if not stream:
                self._respond_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": {"message": str(exc), "type": "server_error"}},
                    req_id=req_id,
                )
        finally:
            GLOBAL_METRICS.active_requests.dec(1.0, {"endpoint": "/v1/chat/completions"})

    def _stream_chat_response(
        self, req_id: str, created: int, prompt: str, config: GenerationConfig
    ) -> bool:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Request-ID", req_id)
        rl = getattr(self, "_last_rate_limit", None)
        if rl:
            for k, v in rl.headers().items():
                self.send_header(k, v)
        self._send_cors_headers()
        self.end_headers()

        assert GLOBAL_ENGINE is not None
        last_heartbeat = time.time()
        try:
            for chunk_text, _ in GLOBAL_ENGINE.generate_stream(prompt, config):
                if chunk_text:
                    GLOBAL_METRICS.tokens_generated_total.inc(1.0, {"model": GLOBAL_MODEL_NAME})
                # Send SSE comment heartbeat if > 15s since last write
                now = time.time()
                if now - last_heartbeat > 15.0:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                    last_heartbeat = now

                chunk = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": GLOBAL_MODEL_NAME,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": chunk_text},
                            "finish_reason": None,
                        }
                    ],
                }
                msg = f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                self.wfile.write(msg.encode("utf-8"))
                self.wfile.flush()

            # Send final chunk with finish_reason
            final_chunk = {
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": GLOBAL_MODEL_NAME,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            self.wfile.write(f"data: {json.dumps(final_chunk)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError):
            log.warning("Client disconnected during SSE stream for request %s", req_id)
            return False

    def _handle_text_completions(self, payload: Dict[str, Any]) -> None:
        prompt = payload.get("prompt", "")
        if not prompt or not isinstance(prompt, str):
            self._respond_json(
                HTTPStatus.BAD_REQUEST, {"error": "Missing 'prompt' string in request"}
            )
            return

        if GLOBAL_SAFETY is not None and GLOBAL_SAFETY.enabled:
            allowed, prompt, err_payload = GLOBAL_SAFETY.inspect_prompt(prompt)
            if not allowed and err_payload is not None:
                self._respond_json(HTTPStatus.BAD_REQUEST, err_payload)
                return

        try:
            config = self._extract_gen_config(payload)
        except (TypeError, ValueError) as exc:
            self._respond_json(
                HTTPStatus.BAD_REQUEST,
                {"error": {"message": f"Invalid generation parameter: {exc}", "type": "invalid_request_error"}},
            )
            return
        req_id = f"cmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        start_time = time.time()
        GLOBAL_METRICS.active_requests.inc(1.0, {"endpoint": "/v1/completions"})
        try:
            assert GLOBAL_ENGINE is not None
            if GLOBAL_BATCH_QUEUE is not None:
                text, _ = GLOBAL_BATCH_QUEUE.submit(prompt, config)
            else:
                text, _ = GLOBAL_ENGINE.generate(prompt, config)
            if GLOBAL_SAFETY is not None and GLOBAL_SAFETY.enabled:
                text = GLOBAL_SAFETY.sanitize_output(text).sanitized_text
            resp = {
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": GLOBAL_MODEL_NAME,
                "choices": [
                    {
                        "text": text,
                        "index": 0,
                        "finish_reason": "stop",
                    }
                ],
            }
            GLOBAL_METRICS.tokens_generated_total.inc(
                float(len(text.split())), {"model": GLOBAL_MODEL_NAME}
            )
            self._respond_json(HTTPStatus.OK, resp)
            elapsed = time.time() - start_time
            GLOBAL_METRICS.request_duration_seconds.observe(
                elapsed, {"endpoint": "/v1/completions"}
            )
            GLOBAL_METRICS.requests_total.inc(
                1.0, {"endpoint": "/v1/completions", "method": "POST", "status": "200"}
            )
        except Exception as exc:
            log.exception("Unhandled error during text completion %s", req_id)
            GLOBAL_METRICS.requests_total.inc(
                1.0, {"endpoint": "/v1/completions", "method": "POST", "status": "500"}
            )
            self._respond_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": {"message": str(exc), "type": "server_error"}},
                req_id=req_id,
            )
        finally:
            GLOBAL_METRICS.active_requests.dec(1.0, {"endpoint": "/v1/completions"})

    def log_message(self, format: str, *args: Any) -> None:
        log.info("%s - %s", self.address_string(), format % args)


def run_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    checkpoint: Optional[str] = None,
    tokenizer_path: str = "data/tokenizer/indic_spm.model",
    device: str = "auto",
    api_keys: Optional[List[str]] = None,
    rate_limit_rpm: float = 120.0,
    enable_safety: bool = False,
) -> None:
    """Start the HTTP server on specified host and port."""
    global GLOBAL_ENGINE, GLOBAL_MODEL_NAME, GLOBAL_AUTH, GLOBAL_RATE_LIMITER, GLOBAL_BATCH_QUEUE, GLOBAL_SAFETY

    if enable_safety:
        GLOBAL_SAFETY = SafetyMiddleware(enabled=True)
        log.info("Safety guardrails middleware enabled (PII masking & injection detection)")

    if api_keys:
        for k in api_keys:
            GLOBAL_AUTH.add_key(k)
        log.info("API Key authentication enabled (%d key(s) registered)", len(GLOBAL_AUTH.valid_keys))

    GLOBAL_RATE_LIMITER = TokenBucketRateLimiter(
        requests_per_minute=rate_limit_rpm,
        burst=max(10.0, rate_limit_rpm / 6.0),
    )

    resolved_device = (
        "cuda" if (device == "auto" and torch.cuda.is_available())
        else ("cpu" if device == "auto" else device)
    )

    if not os.path.exists(tokenizer_path):
        raise FileNotFoundError(f"Tokenizer not found: {tokenizer_path}")

    tokenizer = spm.SentencePieceProcessor()
    tokenizer.load(tokenizer_path)

    if checkpoint and os.path.exists(checkpoint):
        model, _ = load_model(checkpoint, device=resolved_device)
        GLOBAL_MODEL_NAME = Path(checkpoint).stem
    else:
        log.warning("No checkpoint provided — starting in demo mode with random weights")
        cfg = ModelConfig()
        model = IndicLLM(cfg).to(resolved_device)
        GLOBAL_MODEL_NAME = "indic-llm-demo"

    GLOBAL_ENGINE = InferenceEngine(model, tokenizer, device=torch.device(resolved_device))
    GLOBAL_METRICS.model_loaded.set(1.0, {"model": GLOBAL_MODEL_NAME})

    GLOBAL_BATCH_QUEUE = DynamicBatchQueue(
        generate_fn=GLOBAL_ENGINE.generate,
        max_batch_size=8,
        max_wait_ms=15.0,
    )
    GLOBAL_BATCH_QUEUE.start()

    server_address = (host, port)
    httpd = ThreadingHTTPServer(server_address, LLMRequestHandler)
    log.info("Indic LLM API server listening on http://%s:%d", host, port)
    log.info("Endpoints: /v1/chat/completions | /v1/completions | /v1/models | /health")

    def handle_shutdown(signum: int, frame: Any) -> None:
        log.info("Received termination signal (%d). Commencing graceful request drain...", signum)
        SHUTDOWN_EVENT.set()

        # Allow in-flight requests up to 10s to complete
        drain_deadline = time.time() + 10.0
        while GLOBAL_METRICS.active_requests.get() > 0 and time.time() < drain_deadline:
            time.sleep(0.1)

        active = GLOBAL_METRICS.active_requests.get()
        if active > 0:
            log.warning("Drain timeout reached with %d active request(s) remaining.", int(active))
        else:
            log.info("All active requests successfully drained.")

        if GLOBAL_BATCH_QUEUE is not None:
            GLOBAL_BATCH_QUEUE.stop()

        threading.Thread(target=httpd.shutdown, daemon=True).start()

    # Register OS termination signals
    try:
        signal.signal(signal.SIGINT, handle_shutdown)
        if hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, handle_shutdown)
    except (ValueError, AttributeError):
        pass

    try:
        httpd.serve_forever()
    except (KeyboardInterrupt, SystemExit):
        log.info("Server terminated.")
    finally:
        httpd.server_close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Indic LLM API Server")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host interface")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on")
    parser.add_argument("--checkpoint", type=str, default=None, help="Model checkpoint path")
    parser.add_argument("--tokenizer", type=str, default="data/tokenizer/indic_spm.model")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument(
        "--api-key",
        type=str,
        action="append",
        default=[],
        help="Allowed API key(s) for Bearer authentication (flag can be repeated)",
    )
    parser.add_argument(
        "--rate-limit",
        type=float,
        default=120.0,
        help="Rate limit in requests per minute (default: 120.0)",
    )
    parser.add_argument(
        "--enable-safety",
        action="store_true",
        help="Enable safety guardrails (PII redaction & prompt injection filtering)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_server(
        host=args.host,
        port=args.port,
        checkpoint=args.checkpoint,
        tokenizer_path=args.tokenizer,
        device=args.device,
        api_keys=args.api_key,
        rate_limit_rpm=args.rate_limit,
        enable_safety=args.enable_safety,
    )
