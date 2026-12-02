"""Advanced SILK Agent with reflection, self-correction, sub-agents, and planning."""

from __future__ import annotations

import inspect
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set

from silk.mcp_client import MCPManager
from silk.memory import MemoryStore, TaskRecord
from silk.providers import ModelProvider, ModelResponse, ToolCall, ToolSpec
from silk.tools import BuiltinToolkit


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(slots=True)
class StepResult:
    """Result of executing a single plan step."""
    step: str
    output: str
    success: bool
    tools_used: List[str] = field(default_factory=list)
    error: Optional[str] = None
    duration_ms: float = 0.0


@dataclass(slots=True)
class Plan:
    """A structured plan with steps and metadata."""
    steps: List[str]
    goal: str
    created_at: str = field(default_factory=_utc_now)
    estimated_steps: int = 0
    complexity: str = "medium"  # low, medium, high


@dataclass(slots=True)
class Reflection:
    """Self-reflection on task progress."""
    assessment: str  # on_track, stuck, deviated, completed
    issues: List[str]
    adjustments: List[str]
    confidence: float  # 0.0 - 1.0


class SubAgent:
    """Lightweight sub-agent for specialized tasks."""

    def __init__(
        self,
        name: str,
        provider: ModelProvider,
        memory: MemoryStore,
        mcp: Optional[MCPManager],
        system_instruction: str,
        workspace_root: Path,
    ):
        self.name = name
        self.provider = provider
        self.memory = memory
        self.mcp = mcp
        self.system_instruction = system_instruction
        self.workspace_root = workspace_root
        self.history: List[Dict[str, Any]] = []

    def execute(self, task: str, max_turns: int = 5) -> str:
        """Execute a focused sub-task."""
        from silk.agent import SilkAgent
        from silk.tools import BuiltinToolkit

        toolkit = BuiltinToolkit(memory=self.memory, workspace_root=self.workspace_root)
        agent = SilkAgent(
            provider=self.provider,
            memory=self.memory,
            mcp=self.mcp,
            workspace_root=self.workspace_root,
            system_instruction=self.system_instruction,
            max_tool_turns=max_turns,
        )
        return agent.chat_turn(task, mode="fast")


class AdvancedSilkAgent:
    """
    Advanced agent with:
    - Plan-Execute-Verify with reflection
    - Self-correction and replanning
    - Sub-agent delegation
    - Structured reasoning traces
    - Tool use optimization
    """

    def __init__(
        self,
        provider: ModelProvider,
        memory: MemoryStore,
        mcp: Optional[MCPManager] = None,
        *,
        workspace_root: Path | None = None,
        system_instruction: str = "",
        max_tool_turns: int = 10,
        enable_reflection: bool = True,
        enable_subagents: bool = True,
        max_reflection_turns: int = 3,
        subagent_provider: Optional[ModelProvider] = None,
    ) -> None:
        self.provider = provider
        self.memory = memory
        self.mcp = mcp
        self.workspace_root = workspace_root or Path.cwd()
        self.system_instruction = system_instruction or self._default_system_prompt()
        self.max_tool_turns = max_tool_turns
        self.enable_reflection = enable_reflection
        self.enable_subagents = enable_subagents
        self.max_reflection_turns = max_reflection_turns
        self.subagent_provider = subagent_provider or provider

        self.toolkit = BuiltinToolkit(memory=memory, workspace_root=self.workspace_root)
        self.history: List[Dict[str, Any]] = []
        self.subagents: Dict[str, SubAgent] = {}
        self.reasoning_traces: List[Dict[str, Any]] = []

        # Initialize default sub-agents
        if self.enable_subagents:
            self._init_subagents()

    def _default_system_prompt(self) -> str:
        return (
            "You are SILK, an advanced autonomous agent with persistent memory, "
            "planning capabilities, and tool access. You excel at:\n"
            "1. Breaking complex goals into executable steps\n"
            "2. Using tools to gather information and take action\n"
            "3. Reflecting on progress and self-correcting\n"
            "4. Delegating to specialized sub-agents when beneficial\n"
            "5. Maintaining long-term context across sessions\n\n"
            "Always plan before acting. Verify your work. Be honest about uncertainty."
        )

    def _init_subagents(self) -> None:
        """Initialize specialized sub-agents."""
        subagent_configs = {
            "coder": (
                "You are a code specialist. Write clean, correct, well-documented code. "
                "Follow best practices. Explain your approach before coding."
            ),
            "researcher": (
                "You are a research specialist. Find, synthesize, and cite information. "
                "Use tools to search memory, read files, and explore. Be thorough."
            ),
            "planner": (
                "You are a planning specialist. Break goals into clear, ordered steps. "
                "Identify dependencies, risks, and verification criteria."
            ),
            "reviewer": (
                "You are a code/plan reviewer. Find bugs, security issues, logic errors, "
                "and style violations. Suggest concrete improvements."
            ),
        }

        for name, instruction in subagent_configs.items():
            self.subagents[name] = SubAgent(
                name=name,
                provider=self.subagent_provider,
                memory=self.memory,
                mcp=self.mcp,
                system_instruction=instruction,
                workspace_root=self.workspace_root,
            )

    def _all_tools(self) -> List[ToolSpec]:
        tools = self.toolkit.specs()
        if self.mcp is not None:
            tools.extend(self.mcp.all_tools())
        return tools

    def _execute_tool(self, name: str, arguments: Dict[str, Any]) -> str:
        builtin_result = self.toolkit.execute(name, arguments)
        if builtin_result is not None:
            return builtin_result
        if self.mcp is not None and "__" in name:
            return self.mcp.call_tool(name, arguments)
        return json.dumps({"error": f"Unknown tool: {name}"})

    def _call_provider(
        self,
        messages: List[Dict[str, Any]],
        *,
        system_instruction: str,
        tools: List[ToolSpec] | None,
        mode: str = "fast",
    ) -> ModelResponse:
        if hasattr(self.provider, 'generate') and "mode" in inspect.signature(self.provider.generate).parameters:
            return self.provider.generate(  # type: ignore[call-arg]
                messages,
                system_instruction=system_instruction,
                tools=tools,
                mode=mode,
            )
        return self.provider.generate(
            messages,
            system_instruction=system_instruction,
            tools=tools,
        )

    # ═══════════════════════════════════════════════════════════════════════
    # PLANNING
    # ═══════════════════════════════════════════════════════════════════════

    def create_plan(self, goal: str, context: str = "", max_steps: int = 12) -> Plan:
        """Create a structured plan using the planner sub-agent or main model."""
        if self.enable_subagents and "planner" in self.subagents:
            planner = self.subagents["planner"]
            prompt = f"Create a detailed step-by-step plan for: {goal}\n\nContext: {context}\n\nReturn ONLY numbered steps, max {max_steps}."
            plan_text = planner.execute(prompt)
        else:
            prompt = (
                f"Create a concise numbered step-by-step plan (max {max_steps} steps) "
                f"for: {goal}\nContext: {context}\nReturn ONLY the numbered steps."
            )
            response = self._call_provider(
                [{"role": "user", "content": prompt}],
                system_instruction=self.system_instruction,
                tools=None,
                mode="reasoning",
            )
            plan_text = response.text

        steps = self._parse_plan(plan_text, max_steps)
        return Plan(
            steps=steps,
            goal=goal,
            estimated_steps=len(steps),
            complexity="high" if len(steps) > 8 else "medium" if len(steps) > 4 else "low",
        )

    @staticmethod
    def _parse_plan(plan_text: str, max_steps: int) -> List[str]:
        steps: List[str] = []
        for raw in plan_text.splitlines():
            line = raw.strip().lstrip("-*").strip()
            if not line:
                continue
            idx = 0
            while idx < len(line) and line[idx].isdigit():
                idx += 1
            if idx > 0 and idx < len(line) and line[idx] in {".", ")"}:
                line = line[idx + 1:].strip()
            if line:
                steps.append(line)
        return steps[:max_steps] if steps else [plan_text.strip() or "Complete the goal"]

    # ═══════════════════════════════════════════════════════════════════════
    # REFLECTION
    # ═══════════════════════════════════════════════════════════════════════

    def reflect(self, plan: Plan, executed_steps: List[StepResult], goal: str) -> Reflection:
        """Reflect on progress and decide on adjustments."""
        if not self.enable_reflection:
            return Reflection(
                assessment="on_track",
                issues=[],
                adjustments=[],
                confidence=0.8,
            )

        step_summary = "\n".join(
            f"Step {i+1}: {s.step} -> {'✓' if s.success else '✗'} {s.output[:100]}"
            for i, s in enumerate(executed_steps)
        )

        prompt = f"""
Goal: {goal}
Plan ({len(plan.steps)} steps): {', '.join(plan.steps)}

Executed so far:
{step_summary}

Assess progress. Return JSON:
{{
  "assessment": "on_track|stuck|deviated|completed",
  "issues": ["issue1", "issue2"],
  "adjustments": ["adjustment1", "adjustment2"],
  "confidence": 0.0-1.0
}}
"""

        for _ in range(self.max_reflection_turns):
            response = self._call_provider(
                [{"role": "user", "content": prompt}],
                system_instruction="You are a critical self-reflection module. Be honest and specific.",
                tools=None,
                mode="reasoning",
            )
            try:
                data = json.loads(response.text)
                return Reflection(
                    assessment=data.get("assessment", "on_track"),
                    issues=data.get("issues", []),
                    adjustments=data.get("adjustments", []),
                    confidence=float(data.get("confidence", 0.5)),
                )
            except json.JSONDecodeError:
                prompt += "\n\nReturn ONLY valid JSON."

        return Reflection(
            assessment="stuck",
            issues=["Reflection parsing failed"],
            adjustments=["Simplify approach", "Break steps down further"],
            confidence=0.3,
        )

    # ═══════════════════════════════════════════════════════════════════════
    # STEP EXECUTION WITH SUB-AGENTS
    # ═══════════════════════════════════════════════════════════════════════

    def execute_step(
        self,
        step: str,
        plan: Plan,
        step_index: int,
        context: str = "",
    ) -> StepResult:
        """Execute a single plan step, optionally delegating to sub-agent."""
        import time
        start = time.time()

        # Determine if sub-agent should handle this
        subagent_name = self._select_subagent(step)
        tools_used = []

        try:
            if subagent_name and subagent_name in self.subagents:
                subagent = self.subagents[subagent_name]
                prompt = f"Plan step {step_index+1}/{len(plan.steps)}: {step}\nGoal: {plan.goal}\nContext: {context}"
                output = subagent.execute(prompt, max_turns=6)
                tools_used = [f"subagent:{subagent_name}"]
            else:
                # Execute with main agent tool loop
                output = self._execute_with_tools(
                    f"Execute step {step_index+1}/{len(plan.steps)}: {step}",
                    mode="fast",
                )
                tools_used = ["main_agent"]

            duration = (time.time() - start) * 1000
            return StepResult(
                step=step,
                output=output,
                success=True,
                tools_used=tools_used,
                duration_ms=duration,
            )

        except Exception as exc:
            duration = (time.time() - start) * 1000
            return StepResult(
                step=step,
                output=str(exc),
                success=False,
                tools_used=tools_used,
                error=str(exc),
                duration_ms=duration,
            )

    def _select_subagent(self, step: str) -> Optional[str]:
        """Select appropriate sub-agent based on step content."""
        step_lower = step.lower()
        if any(kw in step_lower for kw in ["code", "implement", "write", "function", "class", "script", "debug", "fix"]):
            return "coder"
        if any(kw in step_lower for kw in ["research", "find", "search", "analyze", "investigate", "explore", "document"]):
            return "researcher"
        if any(kw in step_lower for kw in ["plan", "design", "architect", "structure", "outline"]):
            return "planner"
        if any(kw in step_lower for kw in ["review", "audit", "check", "verify", "validate", "test"]):
            return "reviewer"
        return None

    def _execute_with_tools(
        self,
        user_input: str,
        *,
        mode: str = "fast",
        system_instruction: Optional[str] = None,
    ) -> str:
        """Execute a turn with tool loop."""
        memories = self.memory.search_memories(user_input, limit=4)
        sys_prompt = system_instruction or self.system_instruction
        if memories:
            mem_block = "\n".join(f"- {m.content}" for m in memories)
            sys_prompt = f"{sys_prompt}\n\nRelevant long-term memory:\n{mem_block}"

        self.history.append({"role": "user", "content": user_input})
        tools = self._all_tools()

        for _ in range(self.max_tool_turns):
            response = self._call_provider(
                self.history,
                system_instruction=sys_prompt,
                tools=tools,
                mode=mode,
            )
            if not response.tool_calls:
                self.history.append({"role": "assistant", "content": response.text})
                return response.text

            self.history.append({"role": "assistant", "content": response.text or ""})
            for call in response.tool_calls:
                try:
                    output = self._execute_tool(call.name, call.arguments)
                except Exception as exc:
                    output = json.dumps({"error": str(exc)})
                self.history.append(
                    {
                        "role": "tool",
                        "name": call.name,
                        "tool_call_id": call.id,
                        "content": output,
                    }
                )

        raise RuntimeError("Exceeded max_tool_turns without a final response.")

    # ═══════════════════════════════════════════════════════════════════════
    # MAIN TASK LOOP WITH REFLECTION & REPLANNING
    # ═══════════════════════════════════════════════════════════════════════

    def run_task_advanced(
        self,
        task_id: int,
        max_replans: int = 2,
    ) -> TaskRecord:
        """Execute task with Plan-Execute-Reflect-Replan-Verify loop."""
        task = self.memory.get_task(task_id)
        if task is None:
            raise ValueError(f"Task {task_id} not found")
        if task.status == "completed":
            return task

        replans = 0
        all_step_results: List[StepResult] = []

        while replans <= max_replans:
            # 1. Plan (or replan)
            context = ""
            if replans > 0:
                context = f"REPLAN #{replans}. Previous issues: " + "; ".join(
                    r.error for r in all_step_results if r.error
                )

            plan = self.create_plan(task.goal, context)
            self.memory.append_checkpoint(
                task_id,
                f"Planned {len(plan.steps)} steps (replan {replans}): " + " | ".join(plan.steps),
                status="in_progress",
            )

            # 2. Execute steps
            step_results: List[StepResult] = []
            for idx, step in enumerate(plan.steps):
                result = self.execute_step(step, plan, idx, context)
                step_results.append(result)
                all_step_results.append(result)

                self.memory.append_checkpoint(
                    task_id,
                    f"Step {idx+1}/{len(plan.steps)}: {step} -> {'OK' if result.success else 'FAILED'}",
                    status="in_progress",
                )

                # Early reflection every 3 steps
                if (idx + 1) % 3 == 0 and idx < len(plan.steps) - 1:
                    reflection = self.reflect(plan, step_results, task.goal)
                    if reflection.assessment in {"stuck", "deviated"}:
                        self.memory.append_checkpoint(
                            task_id,
                            f"Reflection: {reflection.assessment}. Issues: {reflection.issues}. Adjusting.",
                            status="in_progress",
                        )
                        # Could inject adjustments here
                        break

            # 3. Reflect on completed execution
            reflection = self.reflect(plan, step_results, task.goal)
            self.reasoning_traces.append({
                "task_id": task_id,
                "replan": replans,
                "plan": plan.steps,
                "results": [
                    {"step": r.step, "success": r.success, "output": r.output[:200]}
                    for r in step_results
                ],
                "reflection": {
                    "assessment": reflection.assessment,
                    "issues": reflection.issues,
                    "adjustments": reflection.adjustments,
                    "confidence": reflection.confidence,
                },
            })

            # 4. Decide: replan, continue, or verify
            if reflection.assessment == "completed" or replans >= max_replans:
                break
            elif reflection.assessment in {"stuck", "deviated"}:
                replans += 1
                continue
            else:
                # on_track but not done - could continue with more steps
                break

        # 5. Final verification
        verify_prompt = (
            f"Verify the original goal is fully satisfied.\n"
            f"Goal: {task.goal}\n\n"
            f"All executed steps:\n" +
            "\n".join(f"Step: {r.step}\nResult: {r.output}" for r in all_step_results) +
            "\n\nProvide final verified summary."
        )

        final_summary = self._execute_with_tools(verify_prompt, mode="reasoning")

        return self.memory.append_checkpoint(
            task_id,
            "Verified and completed task.",
            status="completed",
            result=final_summary,
        )

    # ═══════════════════════════════════════════════════════════════════════
    # CHAT INTERFACE
    # ═══════════════════════════════════════════════════════════════════════

    def chat_turn(self, user_input: str, *, mode: str = "fast") -> str:
        """Single chat turn with memory and tools."""
        return self._execute_with_tools(user_input, mode=mode)

    def get_reasoning_trace(self, task_id: int) -> List[Dict[str, Any]]:
        """Get reasoning traces for a task."""
        return [t for t in self.reasoning_traces if t.get("task_id") == task_id]


# ═══════════════════════════════════════════════════════════════════════
# FACTORY
# ═══════════════════════════════════════════════════════════════════════

def create_advanced_agent(
    provider: ModelProvider,
    memory: MemoryStore,
    mcp: Optional[MCPManager] = None,
    workspace_root: Optional[Path] = None,
    **kwargs,
) -> AdvancedSilkAgent:
    """Factory to create advanced agent with defaults."""
    return AdvancedSilkAgent(
        provider=provider,
        memory=memory,
        mcp=mcp,
        workspace_root=workspace_root,
        **kwargs,
    )