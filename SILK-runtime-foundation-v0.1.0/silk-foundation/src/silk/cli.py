"""Command-line entry point for local SILK experiments."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from silk.models import OpenAICompatibleModel
from silk.runtime import AgentRuntime
from silk.store import SQLiteStore
from silk.tools import default_registry


def build_runtime() -> AgentRuntime:
    model = OpenAICompatibleModel.from_env()
    db_path = Path(os.environ.get("SILK_DB_PATH", ".silk/silk.sqlite3"))
    store = SQLiteStore(db_path)
    return AgentRuntime(model=model, store=store, tools=default_registry(store))


def _print_result(result) -> None:
    print(f"Task: {result.task_id}")
    print(f"Status: {result.status}")
    if result.message:
        print(result.message)
    if result.pending_tool:
        action = result.pending_tool
        print("\nApproval required before this action can run:")
        print(f"Tool: {action['name']}")
        print(f"Reason: {action.get('reason') or '(not provided)'}")
        print(f"Arguments: {action['arguments']}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="silk", description="SILK persistent agent runtime")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="create and run a task")
    run_parser.add_argument("goal", help="the task SILK should work on")
    resume_parser = subparsers.add_parser("resume", help="resume an existing task")
    resume_parser.add_argument("task_id", help="task UUID printed when the task was created")
    args = parser.parse_args()

    try:
        runtime = build_runtime()
        task_id = runtime.create_task(args.goal) if args.command == "run" else args.task_id
        result = runtime.run(task_id)
        while result.status == "awaiting_approval" and result.pending_tool:
            _print_result(result)
            answer = input("Approve this action? [y/N] ").strip().lower()
            approved = answer in {"y", "yes"}
            result = runtime.run(task_id, approval=approved)
        _print_result(result)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"SILK stopped: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
