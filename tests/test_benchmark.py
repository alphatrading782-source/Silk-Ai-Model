import json

import pytest

from silk.models import ChatMessage
from silk.reasoning.benchmark import load_tasks, run_benchmark


ANALYSIS = {
    "summary": "A basic arithmetic task.",
    "known_facts": ["The expression is provided."],
    "assumptions": [],
    "unknowns": [],
    "proposed_approach": ["Calculate carefully."],
    "success_criteria": ["Return the correct number."],
}
CRITIQUE = {
    "verdict": "accept",
    "risk_level": "low",
    "issues": [],
    "missing_information": [],
    "contradictions": [],
}
SYNTHESIS = {
    "answer": "437",
    "reasoning_summary": "The multiplication result is 437.",
    "assumptions": [],
    "uncertainties": [],
    "verification_checks": ["Recompute 19 times 23."],
    "confidence": 0.9,
}


class FakeModel:
    def __init__(self):
        self.responses = [ANALYSIS, CRITIQUE, SYNTHESIS] * 3

    def complete(self, messages: list[ChatMessage]) -> str:
        return json.dumps(self.responses.pop(0))


def test_benchmark_records_pass_rate_and_trials():
    task = {
        "id": "math-1",
        "category": "math",
        "goal": "What is 19 multiplied by 23?",
        "checks": [{"name": "answer", "type": "numeric_equals", "expected": 437}],
    }
    report = run_benchmark(FakeModel(), [task], trials=1)
    assert report["total_runs"] == 1
    assert report["passed_runs"] == 1
    assert report["task_success_rate"] == 1.0
    assert report["checks_passed"] == 1


def test_load_tasks_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "tasks.json"
    path.write_text(json.dumps({
        "version": 1,
        "tasks": [
            {"id": "same", "category": "x", "goal": "one", "checks": [{"name": "n", "type": "equals", "expected": "a"}]},
            {"id": "same", "category": "x", "goal": "two", "checks": [{"name": "n", "type": "equals", "expected": "b"}]}
        ]
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        load_tasks(path)


def test_trials_are_bounded():
    with pytest.raises(ValueError, match="trials"):
        run_benchmark(FakeModel(), [{
            "id": "math-1", "category": "math", "goal": "x",
            "checks": [{"name": "n", "type": "equals", "expected": "x"}],
        }], trials=11)
