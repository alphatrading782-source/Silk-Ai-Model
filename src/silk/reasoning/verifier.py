"""Deterministic verification utilities; these checks do not call an AI model."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "passed": self.passed, "detail": self.detail}


def verify_text(*, name: str, text: str, check: str, expected: Any) -> CheckResult:
    """Perform a bounded, deterministic check against a text output.

    Supported checks: equals, contains, regex, json_valid, numeric_equals.
    Regex patterns are limited to 500 characters and text inputs to 100,000.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("check name must be non-empty")
    if not isinstance(text, str) or len(text) > 100_000:
        raise ValueError("text must be a string of at most 100000 characters")
    if not isinstance(check, str):
        raise ValueError("check type must be a string")

    try:
        if check == "equals":
            passed = text == expected
            detail = "Text matches expected value." if passed else "Text does not match expected value."
        elif check == "contains":
            if not isinstance(expected, str):
                raise ValueError("contains expected value must be a string")
            passed = expected in text
            detail = "Expected substring found." if passed else "Expected substring not found."
        elif check == "regex":
            if not isinstance(expected, str) or len(expected) > 500:
                raise ValueError("regex expected value must be a string of at most 500 characters")
            passed = re.search(expected, text) is not None
            detail = "Pattern matched." if passed else "Pattern did not match."
        elif check == "json_valid":
            json.loads(text)
            passed, detail = True, "Valid JSON."
        elif check == "numeric_equals":
            value = float(text.strip())
            target = float(expected)
            if not math.isfinite(value) or not math.isfinite(target):
                raise ValueError("numeric values must be finite")
            passed = math.isclose(value, target, rel_tol=0.0, abs_tol=1e-9)
            detail = "Numeric value matches." if passed else "Numeric value does not match."
        else:
            raise ValueError("unsupported check type")
    except (ValueError, TypeError, json.JSONDecodeError, re.error) as exc:
        return CheckResult(name=name, passed=False, detail=f"Check could not be completed: {type(exc).__name__}.")
    return CheckResult(name=name, passed=passed, detail=detail)


def verify_all(text: str, checks: list[dict[str, Any]]) -> dict[str, Any]:
    """Run a batch of independent checks and return a compact summary."""
    if not isinstance(checks, list) or len(checks) > 100:
        raise ValueError("checks must be a list of at most 100 items")
    results = []
    for item in checks:
        if not isinstance(item, dict) or set(item) != {"name", "type", "expected"}:
            raise ValueError("each check must contain exactly name, type, expected")
        results.append(verify_text(name=item["name"], text=text, check=item["type"], expected=item["expected"]))
    passed = sum(result.passed for result in results)
    return {
        "total": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "all_passed": passed == len(results),
        "results": [result.to_dict() for result in results],
    }
