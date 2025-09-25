"""Utility helpers for robust JSON parsing of LLM responses."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


JSON_OBJECT_PATTERN = re.compile(r"\{(?:[^{}]|\{[^{}]*\})*\}", re.DOTALL)


@dataclass
class ParsedJSON:
    """Wrapper for parsed JSON content with metadata."""

    data: Dict[str, Any]
    raw_text: str
    source: str


def normalize_json_text(text: str) -> str:
    """Remove markdown fences, XML-like tags, and stray whitespace."""

    cleaned = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL)
    cleaned = cleaned.strip()
    return cleaned


def extract_first_json(text: str) -> Optional[str]:
    """Return the first JSON object-like substring if present."""

    match = JSON_OBJECT_PATTERN.search(text)
    return match.group(0) if match else None


def try_parse_json(text: str) -> Optional[ParsedJSON]:
    """Attempt to parse JSON using several fallback strategies."""

    normalized = normalize_json_text(text)

    # First attempt: direct parse
    try:
        return ParsedJSON(data=json.loads(normalized), raw_text=normalized, source="full")
    except json.JSONDecodeError:
        pass

    # Second attempt: extract first object
    extracted = extract_first_json(normalized)
    if extracted:
        try:
            return ParsedJSON(data=json.loads(extracted), raw_text=extracted, source="substring")
        except json.JSONDecodeError:
            logger.debug("Failed to parse extracted JSON substring", exc_info=True)

    # Third attempt: brace-balancing reconstruction
    reconstructed = _reconstruct_json(normalized)
    if reconstructed:
        try:
            return ParsedJSON(data=json.loads(reconstructed), raw_text=reconstructed, source="reconstructed")
        except json.JSONDecodeError:
            logger.debug("Failed to parse reconstructed JSON", exc_info=True)

    return None


def _reconstruct_json(text: str) -> Optional[str]:
    """Reconstruct best-effort JSON using brace depth tracking."""

    brace_depth = 0
    start_idx = -1

    for idx, char in enumerate(text):
        if char == "{":
            if brace_depth == 0:
                start_idx = idx
            brace_depth += 1
        elif char == "}":
            if brace_depth == 0:
                continue
            brace_depth -= 1
            if brace_depth == 0 and start_idx != -1:
                candidate = text[start_idx : idx + 1]
                try:
                    json.loads(candidate)
                    return candidate
                except json.JSONDecodeError:
                    continue

    return None


