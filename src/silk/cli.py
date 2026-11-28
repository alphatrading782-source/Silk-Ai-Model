"""Command-line interface for SILK."""
from __future__ import annotations

import argparse
import json
import os
import sys

from silk.models import OllamaLocalAdapter, OpenAICompatibleAdapter
from silk.reasoning import ReasoningEngine
from silk.runtime import AgentRuntime
from silk.store import SQLiteStore
from silk.tools import default_registry


def build_model_adapter():
    """Build the explicitly configured model backend; local Ollama is the default."""
    backend = os.getenv("SILK_MODEL_BACKEND", "ollama").strip().lower()
    timeout = float(os.getenv("SILK_REQUEST_TIMEOUT", "120"))

    if backend in {"ollama", "local"}:
        model_name = os.getenv("SILK_LOCAL_MODEL", "").strip()
        if not model_name:
            raise RuntimeError("Set SILK_LOCAL_MODEL to a model installed in Ollama.")
        base_url = os.getenv("SILK_LOCAL_BASE_URL", "http://127.0.0.1:11434").strip()
        return OllamaLocalAdapter(model=model_name, base_url=base_url, timeout=timeout)

    if backend == "openai-compatible":
        api_key = os.getenv("SILK_API_KEY", "").strip()
        model_name = os.getenv("SILK_MODEL", "").strip()
        base_url = os.getenv("SILK_BASE_URL", "https://api.openai.com/v1").strip()
        if not api_key or not model_name:
            raise RuntimeError(
                "For the hosted compatibility backend, set SILK_API_KEY and SILK_MODEL."
            )
        return OpenAICompatibleAdapter(
            api_key=api_key,
            base_url=base_url,
            model=model_name,
            timeout=timeout,
        )

    raise RuntimeError(
        "Unknown SILK_MODEL_BACKEND. Choose 'ollama' or 'openai-compatible'."
    )


def build_runtime() -> AgentRuntime:
    adapter = build_model_adapter()
    db_path = os.getenv("SILK_DB_PATH", ".silk/silk.sqlite3")
    store = SQLiteStore(db_path)
    return AgentRuntime(model=adapter, store=store, tools=default_registry(store))


def main() -> int:
    parser = argparse.ArgumentParser(prog="silk", description="Run SILK reasoning and agent tasks.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="Create and run a persistent agent task.")
    run_parser.add_argument("goal", help="Task objective.")
    reason_parser = subparsers.add_parser(
        "reason",
        aliases=["think"],
        help="Run SILK's analysis, critique, and synthesis pipeline.",
    )
    reason_parser.add_argument("goal", help="Reasoning objective.")
    resume_parser = subparsers.add_parser("resume", help="Resume a paused task.")
    resume_parser.add_argument("task_id", help="Existing task ID.")
    resume_parser.add_argument("--approve", action="store_true", help="Approve a pending tool action.")
    resume_parser.add_argument("--deny", action="store_true", help="Deny a pending tool action.")
    args = parser.parse_args()

    try:
        if args.command in {"reason", "think"}:
            result = ReasoningEngine(build_model_adapter()).reason(args.goal)
            print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
            return 0 if result.status == "ready" else 2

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
