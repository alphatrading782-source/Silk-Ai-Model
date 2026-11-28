"""Strict JSON protocol for model responses."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


class ProtocolError(ValueError):
    pass


@dataclass(frozen=True)
class FinalResponse:
    content: str


@dataclass(frozen=True)
class ToolRequest:
    name: str
    arguments: dict[str, Any]
    reason: str


def parse_response(raw: str) -> FinalResponse | ToolRequest:
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ProtocolError("Model response must be one valid JSON object.") from exc
    if not isinstance(payload, dict):
        raise ProtocolError("Model response must be a JSON object.")
    kind = payload.get("type")
    if kind == "final":
        content = payload.get("content")
        if not isinstance(content, str):
            raise ProtocolError("Final response content must be a string.")
        return FinalResponse(content=content)
    if kind == "tool_call":
        name = payload.get("tool")
        arguments = payload.get("arguments")
        reason = payload.get("reason", "")
        if not isinstance(name, str) or not name.strip():
            raise ProtocolError("Tool name must be a non-empty string.")
        if not isinstance(arguments, dict):
            raise ProtocolError("Tool arguments must be an object.")
        if not isinstance(reason, str):
            raise ProtocolError("Tool reason must be a string.")
        return ToolRequest(name=name, arguments=arguments, reason=reason)
    raise ProtocolError("Response type must be 'final' or 'tool_call'.")
