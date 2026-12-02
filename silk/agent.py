"""Core SILK agent loop with Plan-Execute-Verify, long-term memory, and MCP tools."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

from silk.mcp_client import MCPManager
from silk.memory import MemoryStore, TaskRecord
from silk.providers import ModelProvider, ModelResponse, ToolSpec
from silk.tools import BuiltinToolkit

DEFAULT_SYSTEM_PROMPT = (
    "You are SILK, a capable, honest autonomous agent. "
    "You have access to persistent long-term memory, workspace file tools, task checkpoints, "
    "and MCP tools. Plan carefully, verify your work with tools, and never fabricate results."
)


class SilkAgent:
    """Orchestrates model turns, Plan-Execute-Verify task loops, built-in tools, and MCP."""

    def __init__(
        self,
        provider: ModelProvider,
        memory: MemoryStore,
        mcp: MCPManager | None = None,
        *,
        workspace_root: Path | None = None,
        system_instruction: str = DEFAULT_SYSTEM_PROMPT,
        max_tool_turns: int = 8,
    ) -> None:
        self.provider = provider
        self.memory = memory
        self.mcp = mcp
        self.toolkit = BuiltinToolkit(memory=memory, workspace_root=workspace_root or Path.cwd())
        self.system_instruction = system_instruction
        self.max_tool_turns = max_tool_turns
        self.history: list[dict[str, Any]] = []
        self._supports_mode = "mode" in inspect.signature(provider.generate).parameters

    def _call_provider(
        self,
        messages: list[dict[str, Any]],
        *,
        system_instruction: str,
        tools: list[ToolSpec] | None,
        mode: str,
    ) -> ModelResponse:
        if self._supports_mode:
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

    def _all_tools(self) -> list[ToolSpec]:
        tools = self.toolkit.specs()
        if self.mcp is not None:
            tools.extend(self.mcp.all_tools())
        return tools

    def _execute_tool(self, name: str, arguments: dict[str, Any]) -> str:
        builtin_result = self.toolkit.execute(name, arguments)
        if builtin_result is not None:
            return builtin_result

        if self.mcp is not None and "__" in name:
            return self.mcp.call_tool(name, arguments)

        return json.dumps({"error": f"Unknown tool: {name}"})

    def chat_turn(self, user_input: str, *, mode: str = "fast") -> str:
        """Run one user turn through the model + tool loop and return the final text."""
        memories = self.memory.search_memories(user_input, limit=4)
        sys_prompt = self.system_instruction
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

    @staticmethod
    def _parse_plan(plan_text: str, max_steps: int) -> list[str]:
        steps: list[str] = []
        for raw in plan_text.splitlines():
            line = raw.strip().lstrip("-*").strip()
            if not line:
                continue
            # Strip leading "1." / "1)" numbering
            idx = 0
            while idx < len(line) and line[idx].isdigit():
                idx += 1
            if idx > 0 and idx < len(line) and line[idx] in {".", ")"}:
                line = line[idx + 1 :].strip()
            if line:
                steps.append(line)
        return steps[:max_steps] if steps else [plan_text.strip() or "Complete the goal"]

    def run_task(self, task_id: int, max_steps: int = 5) -> TaskRecord:
        """Execute a long-term task using Plan -> Execute -> Verify with SQLite checkpoints."""
        task = self.memory.get_task(task_id)
        if task is None:
            raise ValueError(f"Task {task_id} not found")
        if task.status == "completed":
            return task

        try:
            # 1. Plan phase (reasoning mode)
            plan_prompt = (
                f"Create a concise numbered step-by-step plan (max {max_steps} steps) "
                f"for task #{task.id}: {task.title}\nGoal: {task.goal}\n"
                "Return ONLY the numbered steps."
            )
            plan_text = self.chat_turn(plan_prompt, mode="reasoning")
            steps = self._parse_plan(plan_text, max_steps=max_steps)
            self.memory.append_checkpoint(
                task_id,
                f"Planned {len(steps)} steps: " + " | ".join(steps),
                status="in_progress",
            )

            # 2. Execute phase (step-by-step with checkpoints)
            step_outputs: list[str] = []
            for idx, step in enumerate(steps, start=1):
                step_out = self.chat_turn(
                    f"Execute step {idx}/{len(steps)}: {step}",
                    mode="fast",
                )
                step_outputs.append(f"Step {idx} ({step}): {step_out}")
                self.memory.append_checkpoint(
                    task_id,
                    f"Finished step {idx}/{len(steps)}: {step}",
                    status="in_progress",
                )

            # 3. Verify phase (reasoning mode)
            verify_prompt = (
                f"Verify that the original goal is fully satisfied.\n"
                f"Goal: {task.goal}\n\n"
                f"Executed steps:\n" + "\n".join(step_outputs) + "\n\n"
                "Provide the final verified summary."
            )
            final_summary = self.chat_turn(verify_prompt, mode="reasoning")
            return self.memory.append_checkpoint(
                task_id,
                "Verified and completed task.",
                status="completed",
                result=final_summary,
            )
        except Exception as exc:
            return self.memory.append_checkpoint(
                task_id,
                f"Task failed: {exc}",
                status="failed",
            )
