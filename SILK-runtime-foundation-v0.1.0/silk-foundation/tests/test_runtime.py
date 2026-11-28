import json

from silk.models import ChatMessage
from silk.runtime import AgentRuntime
from silk.store import SQLiteStore
from silk.tools import default_registry


class FakeModel:
    def __init__(self, responses):
        self.responses = list(responses)

    def complete(self, messages: list[ChatMessage]) -> str:
        assert self.responses, "FakeModel ran out of responses"
        return self.responses.pop(0)


def test_read_only_tool_runs_without_approval(tmp_path):
    store = SQLiteStore(tmp_path / "test.sqlite3")
    store.write_note("project", "SILK")
    model = FakeModel([
        json.dumps({"type": "tool_call", "tool": "read_note", "arguments": {"key": "project"}, "reason": "Read project note"}),
        json.dumps({"type": "final", "content": "The project note says SILK."}),
    ])
    runtime = AgentRuntime(model=model, store=store, tools=default_registry(store))
    task_id = runtime.create_task("What is the project note?")
    result = runtime.run(task_id)
    assert result.status == "completed"
    assert "SILK" in result.message


def test_write_tool_waits_for_approval(tmp_path):
    store = SQLiteStore(tmp_path / "test.sqlite3")
    model = FakeModel([
        json.dumps({"type": "tool_call", "tool": "write_note", "arguments": {"key": "approved", "value": "yes"}, "reason": "Save the result"}),
        json.dumps({"type": "final", "content": "The note was saved after approval."}),
    ])
    runtime = AgentRuntime(model=model, store=store, tools=default_registry(store))
    task_id = runtime.create_task("Save yes under the approved key")

    waiting = runtime.run(task_id)
    assert waiting.status == "awaiting_approval"
    assert store.read_note("approved") is None

    finished = runtime.run(task_id, approval=True)
    assert finished.status == "completed"
    assert store.read_note("approved") == "yes"


def test_denied_write_does_not_execute(tmp_path):
    store = SQLiteStore(tmp_path / "test.sqlite3")
    model = FakeModel([
        json.dumps({"type": "tool_call", "tool": "write_note", "arguments": {"key": "denied", "value": "no"}, "reason": "Save a note"}),
        json.dumps({"type": "final", "content": "I did not save the note because approval was denied."}),
    ])
    runtime = AgentRuntime(model=model, store=store, tools=default_registry(store))
    task_id = runtime.create_task("Save a note")
    waiting = runtime.run(task_id)
    assert waiting.status == "awaiting_approval"

    finished = runtime.run(task_id, approval=False)
    assert finished.status == "completed"
    assert store.read_note("denied") is None
