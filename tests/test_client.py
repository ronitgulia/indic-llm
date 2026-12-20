"""Unit tests for IndicLLMClient SDK."""

import io
import json
import urllib.error
from unittest.mock import MagicMock, patch

import pytest

from inference.client import IndicAPIError, IndicLLMClient


@patch("urllib.request.urlopen")
def test_client_health(mock_urlopen):
    mock_resp = MagicMock()
    mock_resp.read.return_value = b'{"status": "healthy"}'
    mock_resp.__enter__.return_value = mock_resp
    mock_urlopen.return_value = mock_resp

    client = IndicLLMClient("http://localhost:8000")
    res = client.health()
    assert res["status"] == "healthy"


@patch("urllib.request.urlopen")
def test_client_generate(mock_urlopen):
    mock_resp = MagicMock()
    mock_resp.read.return_value = '{"completion": "उत्तर", "language": "hi"}'.encode("utf-8")
    mock_resp.__enter__.return_value = mock_resp
    mock_urlopen.return_value = mock_resp

    client = IndicLLMClient("http://localhost:8000")
    res = client.generate("प्रश्न")
    assert res["completion"] == "उत्तर"
    assert res["language"] == "hi"


@patch("urllib.request.urlopen")
def test_client_openai_chat_completions_with_auth(mock_urlopen):
    mock_resp = MagicMock()
    mock_resp.read.return_value = json.dumps({
        "id": "chatcmpl-1",
        "choices": [{"message": {"role": "assistant", "content": "नमस्ते!"}}],
    }).encode("utf-8")
    mock_resp.__enter__.return_value = mock_resp
    mock_urlopen.return_value = mock_resp

    client = IndicLLMClient("http://localhost:8000/", api_key="sk-test-token")
    res = client.chat_completions([{"role": "user", "content": "Hi"}])
    assert res["choices"][0]["message"]["content"] == "नमस्ते!"

    sent_req = mock_urlopen.call_args[0][0]
    assert sent_req.full_url == "http://localhost:8000/v1/chat/completions"
    assert sent_req.get_header("Authorization") == "Bearer sk-test-token"


@patch("urllib.request.urlopen")
def test_client_http_error_wrapping(mock_urlopen):
    err_body = io.BytesIO(json.dumps({"error": {"message": "Unauthorized"}}).encode("utf-8"))
    mock_urlopen.side_effect = urllib.error.HTTPError(
        url="http://localhost:8000/v1/models",
        code=401,
        msg="Unauthorized",
        hdrs=None,  # type: ignore[arg-type]
        fp=err_body,
    )

    client = IndicLLMClient("http://localhost:8000")
    with pytest.raises(IndicAPIError) as exc_info:
        client.list_models()
    assert exc_info.value.status_code == 401
    assert "Unauthorized" in str(exc_info.value)


@patch("urllib.request.urlopen")
def test_client_wraps_url_error_and_supports_completion_options(mock_urlopen):
    mock_urlopen.side_effect = urllib.error.URLError("connection refused")
    client = IndicLLMClient("http://localhost:8000")
    with pytest.raises(IndicAPIError) as exc_info:
        client.health()
    assert exc_info.value.status_code == 0
    assert "Connection error" in str(exc_info.value)

    mock_resp = MagicMock()
    mock_resp.read.return_value = b'{"choices": [{"text": "ok"}]}'
    mock_resp.__enter__.return_value = mock_resp
    mock_urlopen.side_effect = None
    mock_urlopen.return_value = mock_resp

    client.completions("hello", model="indic-1", stop=["\n"])
    sent_payload = json.loads(mock_urlopen.call_args[0][0].data.decode("utf-8"))
    assert sent_payload["model"] == "indic-1"
    assert sent_payload["stop"] == ["\n"]
