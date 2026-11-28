"""Command-line interface for SILK."""
from __future__ import annotations

import argparse
import os
import sys

from silk.models import OpenAICompatibleAdapter
from silk.runtime import AgentRuntime
from silk.store import SQLiteStore
from silk.tools import default_registry


def build_runtime() -> AgentRuntime:
    api_key = os.getenv("SILK_API_KEY", "").strip()
    base_url = os.getenv("SILK_BASE_URL", "https://api.openai.com/v1").strip()
    model_name = os.getenv("SILK_MODEL", "").strip()
    db_path = os.getenv("SILK_DB_PATH", ".silk/silk.sqlite3")
    if not api_key or not model_name:
        raise RuntimeError("Set SILK_API_KEY and SILK_MODEL before running SILK.")
    adapter = OpenAICompatibleAdapter(
        api_key=api_key,
        base_url=base_url,
        model=model_name,
        timeout=float(os.getenv("SILK_REQUEST_TIMEOUT", "60")),
    )
    store = SQLiteStore(db_path)
    return AgentRuntime(model=adapter, store=store, tools=default_registry(store))


def main() -> int:
    parser = argparse.ArgumentParser(prog="silk", description="Run a bounded SILK agent task.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="Create and run a task.")
    run_parser.add_argument("goal", help="Task objective.")
    resume_parser = subparsers.add_parser("resume", help="Resume a paused task.")
    resume_parser.add_argument("task_id", help="Existing task ID.")
    resume_parser.add_argument("--approve", action="store_true", help="Approve a pending tool action.")
    resume_parser.add_argument("--deny", action="store_true", help="Deny a pending tool action.")
    args = parser.parse_args()

    try:
        runtime = build_runtime()
        if args.command == "run":
            task_id = runtime.create_task(args.goal)
            print(f"Task: {task_id}")
            result = runtime.run(task_id)
        else:
            if args.approve and args.deny:
                parser.error("--approve and --deny cannot be used together.")
            approval = True if args.approve else False if args.deny else None
            result = runtime.run(args.task_id, approval=approval)
        print(f"Status: {result.status}")
        if result.pending_tool:
            print("Pending action:")
            print(result.pending_tool)
            print(f"Resume with: silk resume {result.task_id} --approve")
            print(f"Or deny with: silk resume {result.task_id} --deny")
        if result.message:
            print(result.message)
        return 0 if result.status in {"completed", "paused", "awaiting_approval"} else 1
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
