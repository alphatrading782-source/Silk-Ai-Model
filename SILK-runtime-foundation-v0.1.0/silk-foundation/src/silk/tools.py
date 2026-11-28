"""Explicit tool allowlist with risk classification and input validation."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable

from silk.store import SQLiteStore


class Risk(str, Enum):
    READ_ONLY = "read_only"
    APPROVAL_REQUIRED = "approval_required"


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    risk: Risk
    required: dict[str, type]
    function: Callable[[dict[str, Any]], Any]

    def validate(self, arguments: dict[str, Any]) -> None:
        extra = [key for key in arguments if key not in self.required]
        if extra:
            raise ValueError(f"Unexpected argument(s): {', '.join(extra)}")
        missing = [key for key in self.required if key not in arguments]
        if missing:
            raise ValueError(f"Missing required argument(s): {', '.join(missing)}")
        for key, expected_type in self.required.items():
            value = arguments[key]
            if expected_type is str and not isinstance(value, str):
                raise ValueError(f"Argument '{key}' must be a string.")
            if expected_type is str and (not value.strip() or len(value) > 20000):
                raise ValueError(f"Argument '{key}' must contain 1–20000 non-whitespace characters.")
            if expected_type is int and (not isinstance(value, int) or isinstance(value, bool)):
                raise ValueError(f"Argument '{key}' must be an integer.")


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def describe(self) -> list[dict[str, Any]]:
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "risk": tool.risk.value,
                "required_arguments": list(tool.required),
            }
            for tool in self._tools.values()
        ]


def default_registry(store: SQLiteStore) -> ToolRegistry:
    """Return a deliberately small, local-only starter toolset."""
    registry = ToolRegistry()
    registry.register(
        Tool(
            name="list_notes",
            description="List the keys and values of notes saved in SILK's local SQLite memory.",
            risk=Risk.READ_ONLY,
            required={},
            function=lambda _: store.list_notes(),
        )
    )
    registry.register(
        Tool(
            name="read_note",
            description="Read one note from SILK's local SQLite memory by key.",
            risk=Risk.READ_ONLY,
            required={"key": str},
            function=lambda args: {"key": args["key"], "value": store.read_note(args["key"])},
        )
    )
    registry.register(
        Tool(
            name="write_note",
            description="Create or update one note in SILK's local SQLite memory. Requires human approval.",
            risk=Risk.APPROVAL_REQUIRED,
            required={"key": str, "value": str},
            function=lambda args: _write_note(store, args),
        )
    )
    return registry


def _write_note(store: SQLiteStore, arguments: dict[str, Any]) -> dict[str, str]:
    store.write_note(arguments["key"], arguments["value"])
    return {"saved": arguments["key"]}
