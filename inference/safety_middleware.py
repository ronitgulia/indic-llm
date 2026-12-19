"""
Indic LLM — HTTP Serving Safety Middleware
==========================================
Request/response moderation middleware protecting HTTP API endpoints:
  - Scans incoming prompts and chat messages for prompt injection & toxicity
  - Redacts Aadhaar, PAN, Indian mobile numbers, and emails in inputs/outputs
  - Produces standardized OpenAI-compatible 400 error bodies using error_codes
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

repo_root = Path(__file__).resolve().parent.parent
for path in (str(repo_root / "src"), str(repo_root / "inference")):
    if path not in sys.path:
        sys.path.insert(0, path)

try:
    from error_codes import ERR_PII_DETECTED, ERR_SAFETY_VIOLATION
except ImportError:
    from inference.error_codes import (  # type: ignore[no-redef]
        ERR_PII_DETECTED,
        ERR_SAFETY_VIOLATION,
    )

try:
    from guardrails import GuardrailResult, IndicGuardrails
except ImportError:
    from src.guardrails import GuardrailResult, IndicGuardrails  # type: ignore[no-redef]


@dataclass
class SafetyVerdict:
    allowed: bool
    sanitized_messages: List[Dict[str, str]]
    error_code: Optional[str] = None
    reasons: List[str] = field(default_factory=list)
    pii_count: int = 0

    def to_error_payload(self) -> Dict[str, Any]:
        return {
            "error": {
                "message": f"Request blocked by safety guardrails: {', '.join(self.reasons)}",
                "type": "invalid_request_error",
                "code": self.error_code or ERR_SAFETY_VIOLATION,
            }
        }


class SafetyMiddleware:
    """HTTP-layer safety enforcement integrating IndicGuardrails."""

    def __init__(
        self,
        guardrails: Optional[IndicGuardrails] = None,
        block_on_pii: bool = False,
        enabled: bool = True,
    ):
        self.guardrails = guardrails or IndicGuardrails()
        self.block_on_pii = block_on_pii
        self.enabled = enabled

    def inspect_messages(self, messages: List[Dict[str, str]]) -> SafetyVerdict:
        """Inspect and sanitize a list of chat completion message objects."""
        if not self.enabled:
            return SafetyVerdict(allowed=True, sanitized_messages=list(messages))

        sanitized_messages: List[Dict[str, str]] = []
        all_reasons: List[str] = []
        total_pii = 0

        for msg in messages:
            role = msg.get("role", "")
            raw_content = msg.get("content", "")
            content = "" if raw_content is None else (raw_content if isinstance(raw_content, str) else str(raw_content))

            res: GuardrailResult = self.guardrails.process_input(content)
            total_pii += len(res.pii_redacted)
            if not res.is_safe:
                all_reasons.extend(res.flagged_reasons)

            sanitized_msg = dict(msg)
            sanitized_msg["role"] = role
            sanitized_msg["content"] = res.sanitized_text
            sanitized_messages.append(sanitized_msg)

        if all_reasons:
            return SafetyVerdict(
                allowed=False,
                sanitized_messages=sanitized_messages,
                error_code=ERR_SAFETY_VIOLATION,
                reasons=all_reasons,
                pii_count=total_pii,
            )

        if self.block_on_pii and total_pii > 0:
            return SafetyVerdict(
                allowed=False,
                sanitized_messages=sanitized_messages,
                error_code=ERR_PII_DETECTED,
                reasons=["PII_DETECTED"],
                pii_count=total_pii,
            )

        return SafetyVerdict(
            allowed=True,
            sanitized_messages=sanitized_messages,
            pii_count=total_pii,
        )

    def inspect_prompt(self, prompt: str) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
        """Inspect a raw completion prompt string."""
        if not self.enabled:
            return True, prompt, None

        res = self.guardrails.process_input(prompt)
        if not res.is_safe:
            verdict = SafetyVerdict(
                allowed=False,
                sanitized_messages=[],
                error_code=ERR_SAFETY_VIOLATION,
                reasons=res.flagged_reasons,
                pii_count=len(res.pii_redacted),
            )
            return False, res.sanitized_text, verdict.to_error_payload()

        if self.block_on_pii and res.pii_redacted:
            verdict = SafetyVerdict(
                allowed=False,
                sanitized_messages=[],
                error_code=ERR_PII_DETECTED,
                reasons=["PII_DETECTED"],
                pii_count=len(res.pii_redacted),
            )
            return False, res.sanitized_text, verdict.to_error_payload()

        return True, res.sanitized_text, None

    def sanitize_output(self, text: str) -> GuardrailResult:
        """Sanitize generated output text (PII redaction and toxicity scoring)."""
        if not self.enabled:
            return GuardrailResult(is_safe=True, sanitized_text=text)
        return self.guardrails.process_output(text)


GLOBAL_SAFETY = SafetyMiddleware(enabled=True)
