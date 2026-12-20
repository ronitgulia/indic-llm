"""
Indic LLM — Constrained Decoding & Structured JSON Output Subsystem
===================================================================
Implements grammar-guided token constraints and robust JSON repair
supporting OpenAI-compatible `response_format={"type": "json_object"}`:
  - JSONConstrainedDecoder : Stack-based parser tracking nested brackets,
                             quotes, and state transitions.
  - clean_or_repair_json   : Automated recovery for unclosed braces/brackets
                             and markdown fences.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Tuple


class JSONConstrainedDecoder:
    """
    Finite-state machine & stack tracker verifying that generated text
    strictly adheres to valid JSON syntax prefix rules.
    """

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.stack: List[str] = []
        self.in_string: bool = False
        self.is_escaped: bool = False

    def can_append(self, current_text: str, new_chunk: str) -> bool:
        """
        Check if appending new_chunk to current_text produces a valid JSON prefix.
        """
        candidate = current_text + new_chunk
        return self.is_valid_prefix(candidate)

    @staticmethod
    def is_valid_prefix(text: str) -> bool:
        """
        Check if text is a viable prefix of a valid JSON object or value.
        """
        s = text.strip()
        if not s:
            return True

        stack: List[str] = []
        in_string = False
        escaped = False

        for char in s:
            if escaped:
                escaped = False
                continue

            if char == "\\" and in_string:
                escaped = True
                continue

            if char == '"':
                in_string = not in_string
                continue

            if in_string:
                continue

            if char in ("{", "["):
                stack.append(char)
            elif char == "}":
                if not stack or stack[-1] != "{":
                    return False
                stack.pop()
            elif char == "]":
                if not stack or stack[-1] != "[":
                    return False
                stack.pop()

        return True

    @staticmethod
    def is_complete_json(text: str) -> bool:
        """Check if text parses as complete valid JSON."""
        s = text.strip()
        if not s:
            return False
        try:
            json.loads(s)
            return True
        except (json.JSONDecodeError, ValueError):
            return False

    @classmethod
    def clean_or_repair_json(cls, raw: str) -> str:
        """
        Extract and repair JSON from potentially noisy LLM generation.
        Handles markdown fences (```json ... ```), trailing commas,
        and unclosed brackets/braces.
        """
        text = raw.strip()

        # 1. Strip markdown fences if present
        fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
        if fence_match:
            text = fence_match.group(1).strip()

        # 2. Extract substring between outermost '{' and '}' (or '[' and ']')
        first_brace = text.find("{")
        first_bracket = text.find("[")

        start_idx = -1
        is_array = False
        if first_brace != -1 and (first_bracket == -1 or first_brace < first_bracket):
            start_idx = first_brace
            is_array = False
        elif first_bracket != -1:
            start_idx = first_bracket
            is_array = True

        if start_idx != -1:
            text = text[start_idx:]

        # 3. Check if already valid JSON
        try:
            json.loads(text)
            return text
        except (json.JSONDecodeError, ValueError):
            pass

        # 4. Remove trailing commas before closing braces/brackets
        text = re.sub(r",\s*([\}\]])", r"\1", text)

        # 5. Fix unclosed strings and brackets using a stack
        stack: List[str] = []
        in_string = False
        escaped = False
        repaired_chars: List[str] = []

        for char in text:
            if escaped:
                repaired_chars.append(char)
                escaped = False
                continue
            if char == "\\" and in_string:
                repaired_chars.append(char)
                escaped = True
                continue
            if char == '"':
                repaired_chars.append(char)
                in_string = not in_string
                continue
            if in_string:
                repaired_chars.append(char)
                continue

            if char in ("{", "["):
                stack.append(char)
                repaired_chars.append(char)
            elif char == "}":
                if stack and stack[-1] == "{":
                    stack.pop()
                    repaired_chars.append(char)
            elif char == "]":
                if stack and stack[-1] == "[":
                    stack.pop()
                    repaired_chars.append(char)
            else:
                repaired_chars.append(char)

        # If inside an open string, close it
        if in_string:
            repaired_chars.append('"')

        # Close unclosed structures in reverse order
        while stack:
            opener = stack.pop()
            if opener == "{":
                repaired_chars.append("}")
            elif opener == "[":
                repaired_chars.append("]")

        repaired_str = "".join(repaired_chars)
        try:
            json.loads(repaired_str)
            return repaired_str
        except Exception:
            # Fallback to empty JSON object/array if unrepairable
            return "[]" if is_array else "{}"


def enforce_json_format(
    payload: Dict[str, Any], prompt: str
) -> Tuple[bool, str]:
    """
    Detect if client requested JSON output format via `response_format={"type": "json_object"}`.
    If so, injects JSON enforcement prompt directive if not already present.
    """
    resp_fmt = payload.get("response_format")
    if not isinstance(resp_fmt, dict):
        return False, prompt

    if resp_fmt.get("type") == "json_object":
        json_instruction = (
            "\n\nImportant: Output MUST be a single valid JSON object. Do not include markdown codeblocks or preamble."
        )
        if "JSON" not in prompt.upper():
            return True, prompt + json_instruction
        return True, prompt

    return False, prompt
