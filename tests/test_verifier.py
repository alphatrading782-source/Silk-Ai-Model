import json

import pytest

from silk.reasoning.verifier import verify_all, verify_text


@pytest.mark.parametrize(("check", "expected", "text", "passed"), [
    ("equals", "hello", "hello", True),
    ("contains", "world", "hello world", True),
    ("regex", r"^\d{3}$", "123", True),
    ("json_valid", None, '{"ok":true}', True),
    ("numeric_equals", 2.5, "2.5", True),
    ("contains", "absent", "hello", False),
])
def test_supported_checks(check, expected, text, passed):
    result = verify_text(name="test", text=text, check=check, expected=expected)
    assert result.passed is passed


def test_batch_summary():
    result = verify_all("42", [
        {"name": "number", "type": "numeric_equals", "expected": 42},
        {"name": "phrase", "type": "contains", "expected": "nope"},
    ])
    assert result["total"] == 2
    assert result["passed"] == 1
    assert result["failed"] == 1
    assert not result["all_passed"]


def test_bad_regex_returns_failed_check():
    result = verify_text(name="bad regex", text="a", check="regex", expected="[")
    assert not result.passed


def test_unknown_check_type_returns_failed_check():
    result = verify_text(name="unknown", text="a", check="invented", expected=None)
    assert not result.passed


def test_input_limits_and_schema():
    with pytest.raises(ValueError):
        verify_all("x", [{"name": "x", "type": "equals"}])
    with pytest.raises(ValueError):
        verify_text(name="x", text="a" * 100001, check="equals", expected="x")
