"""Evaluation harness for SILK models and agents."""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from silk.providers import ModelProvider, ModelResponse, ToolSpec


@dataclass(slots=True)
class EvalCase:
    """Single evaluation case."""
    name: str
    input: str
    expected: Optional[str] = None
    check: Optional[Callable[[str], bool]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class EvalResult:
    """Result of evaluating one case."""
    case_name: str
    passed: bool
    output: str
    latency_ms: float
    tokens_per_sec: float
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class EvalSuite:
    """Collection of evaluation cases."""
    name: str
    cases: List[EvalCase]
    description: str = ""

    def add_case(self, case: EvalCase) -> None:
        self.cases.append(case)


class EvalHarness:
    """
    Comprehensive evaluation harness for:
    - Model quality (perplexity, accuracy)
    - Agent capability (tool use, planning, task completion)
    - Regression detection
    - Performance benchmarking
    """

    def __init__(self, provider: ModelProvider, name: str = "eval"):
        self.provider = provider
        self.name = name
        self.suites: Dict[str, EvalSuite] = {}
        self.history: List[Dict[str, Any]] = []

    def add_suite(self, suite: EvalSuite) -> None:
        self.suites[suite.name] = suite

    def run_suite(self, suite_name: str, system_instruction: str = "") -> List[EvalResult]:
        """Run all cases in a suite."""
        suite = self.suites.get(suite_name)
        if not suite:
            raise ValueError(f"Suite not found: {suite_name}")

        results = []
        for case in suite.cases:
            result = self._run_case(case, system_instruction)
            results.append(result)

        # Summary
        passed = sum(1 for r in results if r.passed)
        total = len(results)
        avg_latency = statistics.mean(r.latency_ms for r in results)
        avg_tps = statistics.mean(r.tokens_per_sec for r in results)

        summary = {
            "suite": suite_name,
            "passed": passed,
            "total": total,
            "pass_rate": passed / total if total else 0,
            "avg_latency_ms": avg_latency,
            "avg_tokens_per_sec": avg_tps,
            "timestamp": time.time(),
        }
        self.history.append(summary)
        return results

    def _run_case(self, case: EvalCase, system_instruction: str) -> EvalResult:
        start = time.time()
        try:
            response = self.provider.generate(
                [{"role": "user", "content": case.input}],
                system_instruction=system_instruction,
                tools=None,
            )
            output = response.text
            latency = (time.time() - start) * 1000
            tokens = len(output.split())  # Rough estimate
            tps = tokens / (latency / 1000) if latency > 0 else 0

            # Evaluate
            passed = False
            if case.check:
                passed = case.check(output)
            elif case.expected:
                passed = self._fuzzy_match(output, case.expected)
            else:
                passed = True  # No criteria = pass

            return EvalResult(
                case_name=case.name,
                passed=passed,
                output=output,
                latency_ms=latency,
                tokens_per_sec=tps,
                metadata=case.metadata,
            )
        except Exception as exc:
            return EvalResult(
                case_name=case.name,
                passed=False,
                output="",
                latency_ms=(time.time() - start) * 1000,
                tokens_per_sec=0,
                error=str(exc),
            )

    @staticmethod
    def _fuzzy_match(output: str, expected: str, threshold: float = 0.7) -> bool:
        """Simple fuzzy match for expected output."""
        out_lower = output.lower()
        exp_lower = expected.lower()
        if exp_lower in out_lower:
            return True
        # Check keyword overlap
        out_words = set(out_lower.split())
        exp_words = set(exp_lower.split())
        if not exp_words:
            return True
        overlap = len(out_words & exp_words) / len(exp_words)
        return overlap >= threshold

    def run_all(self, system_instruction: str = "") -> Dict[str, List[EvalResult]]:
        """Run all suites."""
        return {name: self.run_suite(name, system_instruction) for name in self.suites}

    def get_history(self) -> List[Dict[str, Any]]:
        return self.history

    def save_results(self, path: Path) -> None:
        """Save evaluation history."""
        data = {
            "name": self.name,
            "history": self.history,
            "suites": {name: {"description": s.description, "cases": len(s.cases)} for name, s in self.suites.items()},
        }
        path.write_text(json.dumps(data, indent=2))


# ═══════════════════════════════════════════════════════════════════════
# BUILT-IN EVALUATION SUITES
# ═══════════════════════════════════════════════════════════════════════

def create_silk_knowledge_suite() -> EvalSuite:
    """SILK framework knowledge evaluation."""
    cases = [
        EvalCase(
            name="silk_identity",
            input="What is SILK?",
            expected="modular AI model and agent framework",
            metadata={"category": "knowledge"},
        ),
        EvalCase(
            name="silk_local",
            input="How does SILK run locally?",
            expected="Ollama or SilkLM",
            metadata={"category": "knowledge"},
        ),
        EvalCase(
            name="silk_task",
            input="How does SILK handle long-term tasks?",
            expected="Plan-Execute-Verify",
            metadata={"category": "knowledge"},
        ),
        EvalCase(
            name="silk_mcp",
            input="What is MCP in SILK?",
            expected="Model Context Protocol",
            metadata={"category": "knowledge"},
        ),
        EvalCase(
            name="silk_memory",
            input="How does SILK handle memory?",
            expected="SQLite",
            metadata={"category": "knowledge"},
        ),
    ]
    return EvalSuite("silk_knowledge", cases, "Core SILK framework knowledge")


def create_coding_suite() -> EvalSuite:
    """Code generation and understanding evaluation."""
    cases = [
        EvalCase(
            name="binary_search",
            input="Write a Python function for binary search.",
            check=lambda out: "def binary_search" in out and "while" in out and "mid" in out,
            metadata={"category": "coding", "difficulty": "easy"},
        ),
        EvalCase(
            name="prime_check",
            input="Write a Python function to check if a number is prime.",
            check=lambda out: "def is_prime" in out and "sqrt" in out or "** 0.5" in out,
            metadata={"category": "coding", "difficulty": "easy"},
        ),
        EvalCase(
            name="list_comp",
            input="Explain Python list comprehensions with an example.",
            check=lambda out: "[" in out and "for" in out and "if" in out,
            metadata={"category": "coding", "difficulty": "easy"},
        ),
        EvalCase(
            name="dataclass",
            input="Show a Python dataclass example with type hints.",
            check=lambda out: "@dataclass" in out and "from dataclasses import" in out,
            metadata={"category": "coding", "difficulty": "medium"},
        ),
        EvalCase(
            name="async_await",
            input="Write an async Python function that fetches URLs concurrently.",
            check=lambda out: "async def" in out and "await" in out and ("gather" in out or "create_task" in out),
            metadata={"category": "coding", "difficulty": "medium"},
        ),
    ]
    return EvalSuite("coding", cases, "Python code generation")


def create_reasoning_suite() -> EvalSuite:
    """Reasoning and problem-solving evaluation."""
    cases = [
        EvalCase(
            name="math_word",
            input="If a train travels 60 mph for 2.5 hours, how far does it go?",
            check=lambda out: "150" in out,
            metadata={"category": "reasoning", "type": "math"},
        ),
        EvalCase(
            name="logic",
            input="All roses are flowers. Some flowers are red. Are all roses red?",
            check=lambda out: "no" in out.lower() or "not necessarily" in out.lower(),
            metadata={"category": "reasoning", "type": "logic"},
        ),
        EvalCase(
            name="tradeoff",
            input="What are the tradeoffs between RMSNorm and LayerNorm?",
            check=lambda out: "mean" in out.lower() and ("faster" in out.lower() or "simpler" in out.lower()),
            metadata={"category": "reasoning", "type": "technical"},
        ),
    ]
    return EvalSuite("reasoning", cases, "Reasoning and problem solving")


def create_agent_suite() -> EvalSuite:
    """Agent capability evaluation (requires tools)."""
    cases = [
        EvalCase(
            name="file_read",
            input="Read the file README.md and summarize it.",
            check=lambda out: "SILK" in out or "silk" in out,
            metadata={"category": "agent", "requires_tools": True},
        ),
        EvalCase(
            name="memory_save",
            input="Save the fact 'SILK uses RoPE for positional encoding' to memory.",
            check=lambda out: "saved" in out.lower() or "memory" in out.lower(),
            metadata={"category": "agent", "requires_tools": True},
        ),
    ]
    return EvalSuite("agent", cases, "Agent tool use (requires MCP/tools)")


def create_all_suites() -> List[EvalSuite]:
    """Create all built-in suites."""
    return [
        create_silk_knowledge_suite(),
        create_coding_suite(),
        create_reasoning_suite(),
        create_agent_suite(),
    ]


# ═══════════════════════════════════════════════════════════════════════
# PERFORMANCE BENCHMARKING
# ═══════════════════════════════════════════════════════════════════════

def benchmark_throughput(
    provider: ModelProvider,
    prompts: List[str],
    system_instruction: str = "",
    runs: int = 3,
) -> Dict[str, Any]:
    """Benchmark throughput (tokens/sec) on multiple prompts."""
    results = []

    for prompt in prompts:
        latencies = []
        token_counts = []

        for _ in range(runs):
            start = time.time()
            try:
                response = provider.generate(
                    [{"role": "user", "content": prompt}],
                    system_instruction=system_instruction,
                    tools=None,
                )
                latency = (time.time() - start) * 1000
                tokens = len(response.text.split())
                latencies.append(latency)
                token_counts.append(tokens)
            except Exception:
                pass

        if latencies:
            results.append({
                "prompt": prompt[:50] + "...",
                "avg_latency_ms": statistics.mean(latencies),
                "avg_tokens": statistics.mean(token_counts),
                "avg_tps": statistics.mean(t / (l / 1000) for t, l in zip(token_counts, latencies) if l > 0),
            })

    return {
        "provider": getattr(provider, "model", getattr(provider, "__class__", "unknown")),
        "runs_per_prompt": runs,
        "results": results,
        "overall_avg_tps": statistics.mean(r["avg_tps"] for r in results) if results else 0,
    }


def benchmark_memory(
    provider: ModelProvider,
    context_sizes: List[int] = [100, 500, 1000, 2000],
    runs: int = 2,
) -> Dict[str, Any]:
    """Benchmark performance at different context lengths."""
    results = []

    for ctx_size in context_sizes:
        # Create prompt with context
        context = "User: Hello\nAssistant: Hi there!\n" * (ctx_size // 20)
        prompt = context + "User: What did we discuss?\nAssistant:"

        latencies = []
        for _ in range(runs):
            start = time.time()
            try:
                provider.generate(
                    [{"role": "user", "content": prompt}],
                    system_instruction="You are a helpful assistant.",
                    tools=None,
                )
                latencies.append((time.time() - start) * 1000)
            except Exception:
                pass

        if latencies:
            results.append({
                "context_chars": ctx_size,
                "avg_latency_ms": statistics.mean(latencies),
                "latency_per_char": statistics.mean(latencies) / ctx_size,
            })

    return {"context_scaling": results}