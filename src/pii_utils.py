"""
Indic LLM — PII Redaction and Pseudonymization Utilities
========================================================
Reusable helpers for redacting sensitive Indian PII inside structured payloads,
logging contexts, and pseudonymizing identifiers without leaking raw secrets.
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, Optional, Tuple

try:
    from guardrails import PIIMasker
except ImportError:
    from src.guardrails import PIIMasker  # type: ignore[no-redef]


def hash_pii_value(value: str, salt: str = "", length: int = 12) -> str:
    """Create a deterministic, non-reversible SHA-256 pseudonym token for logging."""
    if length < 1:
        raise ValueError(f"length must be >= 1, got {length}")
    digest = hashlib.sha256(f"{salt}:{value}".encode("utf-8")).hexdigest()
    return f"pii_{digest[:length]}"


def contains_pii(text: str, masker: Optional[PIIMasker] = None) -> bool:
    """Return True if *text* contains any detectable PII entity."""
    active_masker = masker or PIIMasker()
    _, matches = active_masker.mask(text)
    return len(matches) > 0


def redact_dict_fields(
    record: Dict[str, Any],
    masker: Optional[PIIMasker] = None,
) -> Tuple[Dict[str, Any], int]:
    """
    Recursively redact PII in all string values of a JSON-like dictionary.

    Returns
    -------
    (redacted_record, total_matches)
    """
    active_masker = masker or PIIMasker()
    total_matches = 0

    def _walk(obj: Any) -> Any:
        nonlocal total_matches
        if isinstance(obj, str):
            masked, matches = active_masker.mask(obj)
            total_matches += len(matches)
            return masked
        if isinstance(obj, list):
            return [_walk(item) for item in obj]
        if isinstance(obj, tuple):
            return tuple(_walk(item) for item in obj)
        if isinstance(obj, dict):
            return {k: _walk(v) for k, v in obj.items()}
        return obj

    return _walk(record), total_matches
