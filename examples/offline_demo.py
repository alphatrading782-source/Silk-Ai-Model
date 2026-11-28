"""Run the SILK runtime without a remote model provider."""

from silk.models import ChatMessage
from silk.runtime import AgentRuntime
from silk.store import SQLiteStore
from silk.tools import default_registry


class DemoModel:
    def __init__(self):
        self.responses = iter([
            '{"type":"tool_call","tool":"write_note","arguments":{"key":"demo","value":"SILK is running"},"reason":"Store a demo note"}',
            '{"type":"final","content":"The demo note has been saved with human approval."}',
        ])

    def complete(self, messages: list[ChatMessage]) -> str:
        return next(self.responses)


if __name__ == "__main__":
    store = SQLiteStore(".silk-demo.sqlite3")
    runtime = AgentRuntime(model=DemoModel(), store=store, tools=default_registry(store))
    task_id = runtime.create_task("Save a demo note")
    waiting = runtime.run(task_id)
    print(waiting.status, waiting.pending_tool)
    finished = runtime.run(task_id, approval=True)
    print(finished.status, finished.message)
