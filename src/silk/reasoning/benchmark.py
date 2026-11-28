"""Repeatable local benchmark runner for SILK's structured reasoning pipeline.

The benchmark records final answers and deterministic check results. It does not
collect hidden chain-of-thought or claim to measure general intelligence.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

from silk.models import ModelAdapter
from silk.reasoning.engine import ReasoningEngine
from silk.reasoning.verifier import verify_all


def load_tasks(path: str | Path) -> list[dict[str, Any]]:
    """Load and validate a versioned JSON benchmark file."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Could not read benchmark JSON file.") from exc
    if not isinstance(payload, dict) or payload.get("version") != 1:
        raise ValueError("Benchmark file must be an object with version=1.")
    tasks = payload.get("tasks")
    if not isinstance(tasks, list) or not 1 <= len(tasks) <= 200:
        raise ValueError("Benchmark must contain between 1 and 200 tasks.")
    seen: set[str] = set()
    for task in tasks:
        if not isinstance(task, dict) or set(task) != {"id", "category", "goal", "checks"}:
            raise ValueError("Each task must contain exactly id, category, goal, checks.")
        task_id, category, goal, checks = (
            task["id"], task["category"], task["goal"], task["checks"]
        )
        if not isinstance(task_id, str) or not task_id.strip() or len(task_id) > 100:
            raise ValueError("Each task id must be a non-empty string up to 100 characters.")
        if task_id in seen:
            raise ValueError(f"Duplicate benchmark task id: {task_id}")
        seen.add(task_id)
        if not isinstance(category, str) or not category.strip() or len(category) > 100:
            raise ValueError(f"Task {task_id} has an invalid category.")
        if not isinstance(goal, str) or not goal.strip() or len(goal) > 12_000:
            raise ValueError(f"Task {task_id} has an invalid goal.")
        if not isinstance(checks, list) or not 1 <= len(checks) <= 20:
            raise ValueError(f"Task {task_id} must have 1 to 20 checks.")
        for check in checks:
            if not isinstance(check, dict) or set(check) != {"name", "type", "expected"}:
                raise ValueError(f"Task {task_id} contains an invalid check schema.")
            if not isinstance(check["name"], str) or not check["name"].strip():
                raise ValueError(f"Task {task_id} has a check with an invalid name.")
            supported_checks = {"equals", "contains", "regex", "json_valid", "numeric_equals"}
            if not isinstance(check["type"], str) or check["type"] not in supported_checks:
                raise ValueError(f"Task {task_id} uses an unsupported check type.")
            if check["type"] == "equals" and not isinstance(check["expected"], str):
                raise ValueError(f"Task {task_id} exact-match check requires a string expected value.")
            if check["type"] in {"contains", "regex"} and not isinstance(check["expected"], str):
                raise ValueError(f"Task {task_id} check '{check['name']}' requires a string expected value.")
            if check["type"] == "numeric_equals" and (
                isinstance(check["expected"], bool)
                or not isinstance(check["expected"], (int, float))
            ):
                raise ValueError(f"Task {task_id} check '{check['name']}' requires a numeric expected value.")
            if check["type"] == "json_valid" and check["expected"] is not None:
                raise ValueError(f"Task {task_id} JSON-valid check must have expected=null.")
    return tasks


def run_benchmark(
    model: ModelAdapter,
    tasks: list[dict[str, Any]],
    *,
    trials: int = 1,
) -> dict[str, Any]:
    """Run task trials against a model adapter and verify each final answer."""
    if isinstance(trials, bool) or not isinstance(trials, int) or not 1 <= trials <= 10:
        raise ValueError("trials must be an integer from 1 to 10.")
    if not isinstance(tasks, list) or not 1 <= len(tasks) <= 200:
        raise ValueError("tasks must contain between 1 and 200 entries.")

    engine = ReasoningEngine(model)
    runs: list[dict[str, Any]] = []
    durations: list[float] = []
    categories: dict[str, dict[str, int]] = {}

    for trial in range(1, trials + 1):
        for task in tasks:
            started = time.perf_counter()
            row: dict[str, Any] = {
                "trial": trial,
                "task_id": task["id"],
                "category": task["category"],
            }
            try:
                result = engine.reason(task["goal"])
                checks = verify_all(result.answer, task["checks"])
                row.update({
                    "status": result.status,
                    "answer": result.answer,
                    "checks": checks,
                    "passed": result.status == "ready" and checks["all_passed"],
                })
            except Exception as exc:
                row.update({
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "passed": False,
                })
            elapsed = time.perf_counter() - started
            row["elapsed_seconds"] = round(elapsed, 4)
            durations.append(elapsed)
            runs.append(row)

            stats = categories.setdefault(task["category"], {"total": 0, "passed": 0})
            stats["total"] += 1
            stats["passed"] += int(row["passed"])

    passed_runs = sum(int(row["passed"]) for row in runs)
    total_checks = sum(
        row.get("checks", {}).get("total", 0) for row in runs
    )
    passed_checks = sum(
        row.get("checks", {}).get("passed", 0) for row in runs
    )
    return {
        "benchmark": "silk-core-v0",
        "trials": trials,
        "tasks_per_trial": len(tasks),
        "total_runs": len(runs),
        "passed_runs": passed_runs,
        "failed_runs": len(runs) - passed_runs,
        "task_success_rate": round(passed_runs / len(runs), 4),
        "checks_passed": passed_checks,
        "checks_total": total_checks,
        "check_pass_rate": round(passed_checks / total_checks, 4) if total_checks else 0.0,
        "mean_latency_seconds": round(statistics.mean(durations), 4),
        "categories": {
            name: {
                **counts,
                "success_rate": round(counts["passed"] / counts["total"], 4),
            }
            for name, counts in sorted(categories.items())
        },
        "runs": runs,
        "limitations": [
            "This small benchmark is a development smoke test, not a measure of general intelligence.",
            "Passing deterministic checks does not establish factual correctness outside those checks.",
            "Compare models only under documented, equivalent hardware, prompts, and resource budgets.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run SILK's local reasoning benchmark.")
    parser.add_argument("--tasks", default="benchmarks/core_v0.json", help="Path to benchmark JSON.")
    parser.add_argument("--trials", type=int, default=1, help="Number of trials per task (1-10).")
    parser.add_argument("--output", default="", help="Optional path for the JSON report.")
    args = parser.parse_args()

    try:
        from silk.cli import build_model_adapter

        tasks = load_tasks(args.tasks)
        report = run_benchmark(build_model_adapter(), tasks, trials=args.trials)
        rendered = json.dumps(report, ensure_ascii=False, indent=2)
        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return 0
    except (RuntimeError, ValueError, OSError) as exc:
        parser.exit(2, f"Benchmark error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
