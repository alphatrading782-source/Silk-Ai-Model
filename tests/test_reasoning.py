import json

import pytest

from silk.models import ChatMessage
from silk.reasoning import ReasoningEngine, ReasoningError


ANALYSIS = {
    "summary": "Design a small offline study workflow.",
    "known_facts": ["The workflow should run offline."],
    "assumptions": ["A local model is available."],
    "unknowns": ["Which model is installed."],
    "proposed_approach": ["Check local configuration.", "Run a short trial."],
    "success_criteria": ["No remote provider request is made."],
}
CRITIQUE = {
    "verdict": "accept",
    "risk_level": "low",
    "issues": [],
    "missing_information": [],
    "contradictions": [],
}
SYNTHESIS = {
    "answer": "Use a local model and test it with a small task.",
    "reasoning_summary": "The objective is bounded and its local-only requirement is explicit.",
    "assumptions": ["A compatible local model server is installed."],
    "uncertainties": ["The installed model's quality has not been measured."],
    "verification_checks": ["Confirm the model server is local.", "Run the task without network access."],
    "confidence": 0.78,
}


class FakeModel:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def complete(self, messages: list[ChatMessage]) -> str:
        self.calls.append(messages)
        assert self.responses, "FakeModel ran out of responses"
        response = self.responses.pop(0)
        return response if isinstance(response, str) else json.dumps(response)


def test_reasoning_runs_analysis_critique_and_synthesis_in_order():
    model = FakeModel([ANALYSIS, CRITIQUE, SYNTHESIS])
    result = ReasoningEngine(model).reason("Build an offline study workflow.")

    assert len(model.calls) == 3
    assert result.status == "ready"
    assert result.answer == SYNTHESIS["answer"]
    assert result.confidence == 0.78
    assert result.verification_status == "not_verified"
    assert result.to_dict()["critique"]["verdict"] == "accept"


@pytest.mark.parametrize(
    ("verdict", "expected_status"),
    [("needs_input", "needs_input"), ("blocked", "blocked"), ("revise", "ready")],
)
def test_critique_controls_result_status(verdict, expected_status):
    critique = dict(CRITIQUE, verdict=verdict)
    model = FakeModel([ANALYSIS, critique, SYNTHESIS])
    result = ReasoningEngine(model).reason("Plan a task.")
    assert result.status == expected_status


def test_invalid_analysis_json_stops_pipeline():
    model = FakeModel(["not json"])
    with pytest.raises(ReasoningError, match="valid JSON"):
        ReasoningEngine(model).reason("Solve a problem.")
    assert len(model.calls) == 1


def test_unexpected_schema_field_is_rejected():
    bad = dict(ANALYSIS, extra_field="not allowed")
    model = FakeModel([bad])
    with pytest.raises(ReasoningError, match="schema mismatch"):
        ReasoningEngine(model).reason("Solve a problem.")


@pytest.mark.parametrize("confidence", [-0.1, 1.1, float("nan"), True])
def test_invalid_confidence_is_rejected(confidence):
    synthesis = dict(SYNTHESIS, confidence=confidence)
    model = FakeModel([ANALYSIS, CRITIQUE, synthesis])
    with pytest.raises(ReasoningError, match="confidence"):
        ReasoningEngine(model).reason("Solve a problem.")


def test_empty_and_oversized_goals_are_rejected():
    engine = ReasoningEngine(FakeModel([]), max_goal_chars=5)
    with pytest.raises(ValueError, match="non-empty"):
        engine.reason("  ")
    with pytest.raises(ValueError, match="character limit"):
        engine.reason("Too long")
