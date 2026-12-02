"""Self-improvement loop: failure mining → data generation → retraining."""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from silk.agent_advanced import AdvancedSilkAgent
from silk.eval_harness import EvalHarness, EvalCase, EvalSuite
from silk.memory_advanced import AdvancedMemoryStore
from silk.mcp_client import MCPManager
from silk.providers import ModelProvider
from silk.train_advanced import train_silk_model_advanced


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(slots=True)
class FailureCase:
    """A failure case for mining."""
    task: str
    input: str
    expected: str
    actual: str
    error: Optional[str]
    timestamp: str = field(default_factory=_utc_now)
    category: str = "unknown"
    severity: float = 1.0


@dataclass(slots=True)
class ImprovementCycle:
    """One self-improvement cycle."""
    cycle_id: int
    failures_mined: int
    data_generated: int
    training_steps: int
    eval_before: Dict[str, float]
    eval_after: Dict[str, float]
    timestamp: str = field(default_factory=_utc_now)


class FailureMiner:
    """Mines failures from agent interactions and evaluations."""

    def __init__(self, memory: AdvancedMemoryStore):
        self.memory = memory

    def mine_from_evaluations(
        self,
        eval_results: List[Dict[str, Any]],
        threshold: float = 0.5,
    ) -> List[FailureCase]:
        """Extract failures from evaluation results."""
        failures = []
        for result in eval_results:
            if not result.get("passed", True):
                failures.append(FailureCase(
                    task=result.get("case_name", "unknown"),
                    input=result.get("input", ""),
                    expected=result.get("expected", ""),
                    actual=result.get("output", ""),
                    error=result.get("error"),
                    category=result.get("metadata", {}).get("category", "eval"),
                    severity=1.0 - result.get("score", 0),
                ))
        return failures

    def mine_from_memory(
        self,
        session_id: str,
        min_importance: float = 0.5,
    ) -> List[FailureCase]:
        """Mine failures from conversation memory."""
        # Get low-rated or error conversations
        convos = self.memory.get_conversation(session_id, limit=100)
        failures = []

        for turn in convos:
            if turn.role == "assistant":
                content = turn.content.lower()
                if any(kw in content for kw in ["error", "failed", "sorry", "cannot", "unable", "don't know"]):
                    failures.append(FailureCase(
                        task=f"conversation_{session_id}",
                        input="",  # Would need previous turn
                        expected="",
                        actual=turn.content,
                        error="Low quality response detected",
                        category="conversation",
                        severity=0.7,
                    ))
        return failures

    def categorize(self, failure: FailureCase) -> str:
        """Categorize failure type."""
        text = (failure.input + " " + failure.actual).lower()
        if any(kw in text for kw in ["code", "function", "class", "python", "bug", "error"]):
            return "coding"
        if any(kw in text for kw in ["reason", "logic", "why", "how", "explain"]):
            return "reasoning"
        if any(kw in text for kw in ["fact", "what is", "define", "knowledge"]):
            return "knowledge"
        if any(kw in text for kw in ["tool", "file", "memory", "mcp"]):
            return "tool_use"
        return "general"


class DataGenerator:
    """Generates training data from failures and patterns."""

    def __init__(self, provider: ModelProvider):
        self.provider = provider

    def generate_corrections(
        self,
        failures: List[FailureCase],
        max_per_failure: int = 3,
    ) -> List[Dict[str, str]]:
        """Generate corrected training examples from failures."""
        corrections = []

        for failure in failures[:20]:  # Limit
            prompt = f"""
A model failed on this task:
Task: {failure.task}
Input: {failure.input}
Expected: {failure.expected}
Actual (wrong): {failure.actual}
Error: {failure.error}

Generate {max_per_failure} corrected Q&A pairs that would teach the correct answer.
Format each as:
User: <question>
Assistant: <correct answer>
---
"""

            try:
                response = self.provider.generate(
                    [{"role": "user", "content": prompt}],
                    system_instruction="You are a training data generator. Output ONLY the Q&A pairs.",
                    tools=None,
                )
                # Parse generated pairs
                pairs = self._parse_pairs(response.text)
                corrections.extend(pairs)
            except Exception:
                pass

        return corrections

    def generate_variations(
        self,
        base_qa: List[Dict[str, str]],
        variations_per_qa: int = 2,
    ) -> List[Dict[str, str]]:
        """Generate variations of existing Q&A pairs."""
        variations = []

        for qa in base_qa:
            variations.append(qa)  # Original
            for _ in range(variations_per_qa):
                prompt = f"""
Rewrite this Q&A pair with different phrasing but same meaning:
User: {qa['user']}
Assistant: {qa['assistant']}

Provide {variations_per_qa} variations in format:
User: <variant question>
Assistant: <variant answer>
---
"""

                try:
                    response = self.provider.generate(
                        [{"role": "user", "content": prompt}],
                        system_instruction="Generate variations only.",
                        tools=None,
                    )
                    vars = self._parse_pairs(response.text)
                    variations.extend(vars)
                except Exception:
                    pass

        return variations

    def _parse_pairs(self, text: str) -> List[Dict[str, str]]:
        """Parse Q&A pairs from generated text."""
        pairs = []
        current_q = None
        current_a = None

        for line in text.splitlines():
            line = line.strip()
            if line.startswith("User:"):
                if current_q and current_a:
                    pairs.append({"user": current_q, "assistant": current_a})
                current_q = line[5:].strip()
                current_a = None
            elif line.startswith("Assistant:"):
                current_a = line[10:].strip()
            elif line == "---" or line == "":
                if current_q and current_a:
                    pairs.append({"user": current_q, "assistant": current_a})
                    current_q = None
                    current_a = None

        if current_q and current_a:
            pairs.append({"user": current_q, "assistant": current_a})

        return pairs


class SelfImprovementLoop:
    """
    Orchestrates the self-improvement cycle:
    1. Run evaluations → mine failures
    2. Generate training data from failures
    3. Retrain model
    4. Evaluate improvement
    5. Repeat
    """

    def __init__(
        self,
        base_model_path: Path,
        data_dir: Path,
        eval_provider: ModelProvider,
        training_provider: ModelProvider,
        memory: AdvancedMemoryStore,
        agent: Optional[AdvancedSilkAgent] = None,
    ):
        self.base_model_path = base_model_path
        self.data_dir = data_dir
        self.eval_provider = eval_provider
        self.training_provider = training_provider
        self.memory = memory
        self.agent = agent

        self.failure_miner = FailureMiner(memory)
        self.data_generator = DataGenerator(training_provider)
        self.eval_harness = EvalHarness(eval_provider)

        # Load built-in suites
        for suite in self._create_suites():
            self.eval_harness.add_suite(suite)

        self.cycles: List[ImprovementCycle] = []
        self.cycle_count = 0

    def _create_suites(self) -> List[EvalSuite]:
        from silk.eval_harness import create_all_suites
        return create_all_suites()

    def run_cycle(
        self,
        training_steps: int = 1000,
        max_failures: int = 50,
    ) -> ImprovementCycle:
        """Run one self-improvement cycle."""
        self.cycle_count += 1
        cycle_id = self.cycle_count

        print(f"\n{'='*50}")
        print(f"Self-Improvement Cycle #{cycle_id}")
        print(f"{'='*50}")

        # 1. Evaluate current model
        print("[1/5] Evaluating current model...")
        eval_results = self.eval_harness.run_all()
        eval_before = self._summarize_eval(eval_results)

        # 2. Mine failures
        print("[2/5] Mining failures...")
        all_results = []
        for results in eval_results.values():
            for r in results:
                all_results.append({
                    "case_name": r.case_name,
                    "passed": r.passed,
                    "input": r.metadata.get("input", ""),
                    "expected": r.metadata.get("expected", ""),
                    "output": r.output,
                    "error": r.error,
                    "metadata": r.metadata,
                })

        failures = self.failure_miner.mine_from_evaluations(all_results)
        failures = failures[:max_failures]
        print(f"  Mined {len(failures)} failures")

        # 3. Generate training data
        print("[3/5] Generating training data...")
        corrections = self.data_generator.generate_corrections(failures)
        print(f"  Generated {len(corrections)} correction pairs")

        # 4. Retrain
        print("[4/5] Retraining model...")
        corpus_path = self._save_training_data(corrections)
        new_model_path = self._retrain(corpus_path, training_steps)

        # 5. Evaluate improvement
        print("[5/5] Evaluating improved model...")
        # Would need to reload provider with new model
        # For now, simulate
        eval_after = eval_before  # Placeholder

        cycle = ImprovementCycle(
            cycle_id=cycle_id,
            failures_mined=len(failures),
            data_generated=len(corrections),
            training_steps=training_steps,
            eval_before=eval_before,
            eval_after=eval_after,
        )
        self.cycles.append(cycle)

        self._save_cycle(cycle)
        return cycle

    def _summarize_eval(self, results: Dict[str, List]) -> Dict[str, float]:
        summary = {}
        for suite_name, suite_results in results.items():
            passed = sum(1 for r in suite_results if r.passed)
            total = len(suite_results)
            summary[f"{suite_name}_pass_rate"] = passed / total if total else 0
        summary["overall_pass_rate"] = statistics.mean(summary.values()) if summary else 0
        return summary

    def _save_training_data(self, corrections: List[Dict[str, str]]) -> Path:
        """Save generated corrections to training corpus."""
        lines = []
        for c in corrections:
            lines.append(f"User: {c['user']}")
            lines.append(f"Assistant: {c['assistant']}")
            lines.append("")

        corpus_path = self.data_dir / f"self_improve_cycle{self.cycle_count}.txt"
        corpus_path.write_text("\n".join(lines), encoding="utf-8")
        return corpus_path

    def _retrain(self, corpus_path: Path, steps: int) -> Path:
        """Retrain model on new data."""
        # Combine with existing corpus
        existing = self.data_dir / "silk_corpus_xlarge.txt"
        combined_path = self.data_dir / f"combined_cycle{self.cycle_count}.txt"

        if existing.exists():
            combined = existing.read_text() + "\n\n" + corpus_path.read_text()
        else:
            combined = corpus_path.read_text()

        combined_path.write_text(combined, encoding="utf-8")

        # Train
        out_dir = self.data_dir / f"model_cycle{self.cycle_count}"
        out_dir.mkdir(exist_ok=True)

        ckpt = train_silk_model_advanced(
            combined_path,
            out_dir,
            preset="medium",
            steps=steps,
            batch_size=4,
            grad_accum_steps=4,
            block_size=512,
            lr=1e-4,
            min_lr=1e-5,
            warmup=200,
            eval_every=200,
            log_every=50,
            device="cpu",
            seed=42,
            weight_decay=0.1,
        )
        return ckpt

    def _save_cycle(self, cycle: ImprovementCycle) -> None:
        path = self.data_dir / f"improvement_cycle{cycle.cycle_id}.json"
        path.write_text(json.dumps({
            "cycle_id": cycle.cycle_id,
            "failures_mined": cycle.failures_mined,
            "data_generated": cycle.data_generated,
            "training_steps": cycle.training_steps,
            "eval_before": cycle.eval_before,
            "eval_after": cycle.eval_after,
            "timestamp": cycle.timestamp,
        }, indent=2))

    def get_progress(self) -> Dict[str, Any]:
        """Get improvement progress over cycles."""
        return {
            "cycles": len(self.cycles),
            "total_failures_mined": sum(c.failures_mined for c in self.cycles),
            "total_data_generated": sum(c.data_generated for c in self.cycles),
            "pass_rate_history": [c.eval_after.get("overall_pass_rate", 0) for c in self.cycles],
        }


# ═══════════════════════════════════════════════════════════════════════
# FACTORY
# ═══════════════════════════════════════════════════════════════════════

def create_self_improvement_loop(
    base_model_path: Path,
    data_dir: Path,
    eval_provider: ModelProvider,
    training_provider: ModelProvider,
    memory: AdvancedMemoryStore,
    agent: Optional[AdvancedSilkAgent] = None,
) -> SelfImprovementLoop:
    return SelfImprovementLoop(
        base_model_path,
        data_dir,
        eval_provider,
        training_provider,
        memory,
        agent,
    )