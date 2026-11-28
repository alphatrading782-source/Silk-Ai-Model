"""Parsing and validation for the model/runtime message protocol."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FinalResponse:
    content: str


@dataclass(frozen=True)
class ToolRequest:
    name: str
    arguments: dict[str, Any]
    reason: str


class ProtocolError(ValueError):
    pass


def parse_response(raw: str) -> FinalResponse | ToolRequest:
    """Parse one strict JSON response; do not execute free-form instructions."""
    candidate = raw.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate, flags=re.IGNORECASE)
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ProtocolError("Response must be a single JSON object.") from exc
    if not isinstance(data, dict):
        raise ProtocolError("Response must be a JSON object.")

    kind = data.get("type")
    if kind == "final":
        content = data.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ProtocolError("A final response requires non-empty string content.")
        return FinalResponse(content=content.strip())

    if kind == "tool_call":
        name = data.get("tool")
        arguments = data.get("arguments", {})
        reason = data.get("reason", "")
        if not isinstance(name, str) or not name.strip():
            raise ProtocolError("A tool call requires a tool name.")
        if not isinstance(arguments, dict):
            raise ProtocolError("Tool arguments must be a JSON object.")
        if not isinstance(reason, str):
            raise ProtocolError("Tool call reason must be a string.")
        return ToolRequest(name=name.strip(), arguments=arguments, reason=reason.strip())

    raise ProtocolError("Response type must be either 'final' or 'tool_call'.")
