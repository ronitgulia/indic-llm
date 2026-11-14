"""Unit tests for OpenAI-compatible SSE streaming and request tracing."""

from __future__ import annotations

import json
import sys
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock

repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))
sys.path.insert(0, str(repo_root / "inference"))
sys.path.insert(0, str(repo_root / "src"))

import serve  # noqa: E402
from engine import GenerationConfig  # noqa: E402
from serve import LLMRequestHandler  # noqa: E402


def _make_server_handler(method: str, path: str, body: dict | None = None):
    handler = LLMRequestHandler.__new__(LLMRequestHandler)
    handler.path = path
    handler.command = method
    handler.request_version = "HTTP/1.1"
    handler.headers = {}
    handler.wfile = BytesIO()

    if body is not None:
        raw_body = json.dumps(body).encode("utf-8")
        handler.headers["Content-Length"] = str(len(raw_body))
        handler.headers["Content-Type"] = "application/json"
        handler.rfile = BytesIO(raw_body)
    else:
        handler.rfile = BytesIO()

    handler.send_response = MagicMock()
    handler.send_header = MagicMock()
    handler.end_headers = MagicMock()
    return handler


def test_sse_stream_chat_response_format():
    mock_engine = MagicMock()
    mock_engine.generate_stream.return_value = [("नमस्ते", 20.0), (" दुनिया", 25.0)]
    serve.GLOBAL_ENGINE = mock_engine

    handler = _make_server_handler("POST", "/v1/chat/completions")
    config = GenerationConfig(max_new_tokens=10)

    handler._stream_chat_response("req-123", 1000000, "prompt", config)
    output = handler.wfile.getvalue().decode("utf-8")

    assert "data: " in output
    assert "data: [DONE]" in output

    lines = [line for line in output.split("\n\n") if line.startswith("data: ") and line != "data: [DONE]"]
    assert len(lines) >= 2

    # Verify first delta chunk
    first_chunk = json.loads(lines[0].replace("data: ", ""))
    assert first_chunk["id"] == "req-123"
    assert first_chunk["choices"][0]["delta"]["content"] == "नमस्ते"


def test_sse_client_disconnect_resilience():
    mock_engine = MagicMock()
    mock_engine.generate_stream.return_value = [("token1", 10.0), ("token2", 10.0)]
    serve.GLOBAL_ENGINE = mock_engine

    handler = _make_server_handler("POST", "/v1/chat/completions")
    # Simulate broken socket pipe on second write
    mock_wfile = MagicMock()
    mock_wfile.write.side_effect = [None, BrokenPipeError("Broken pipe")]
    handler.wfile = mock_wfile

    config = GenerationConfig(max_new_tokens=10)
    # Should catch BrokenPipeError and cleanly exit without raising uncaught exception
    handler._stream_chat_response("req-disconnect", 1000000, "prompt", config)
