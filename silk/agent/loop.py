"""The observe → think → act loop, with a step budget and a repair path."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

from . import protocol
from .tools import Toolbox


@dataclass
class AgentResult:
    success: bool
    final: str
    steps: int
    transcript: str
    files_changed: List[str] = field(default_factory=list)
    stopped_reason: str = ""


class AgentLoop:
    def __init__(
        self,
        model_fn: Callable[[str], str],
        toolbox: Toolbox,
        *,
        max_steps: int = 20,
        max_seconds: float = 900.0,
        log_path: Optional[Path] = None,
    ) -> None:
        self.model_fn = model_fn
        self.toolbox = toolbox
        self.max_steps = max_steps
        self.max_seconds = max_seconds
        self.log_path = log_path or (toolbox.sandbox.root / ".silk" / "agent.log")

    def run(self, task: str) -> AgentResult:
        specs = self.toolbox.specs()
        system = protocol.system_prompt(specs, self.toolbox.index.map_text())
        transcript = system + f"\n\nUSER: TASK: {task.strip()}\n"
        names = [spec.name for spec in specs]
        started = time.time()
        last_call: Optional[str] = None
        repeats = 0
        used_web = False
        nudged_citation = False

        for step in range(1, self.max_steps + 1):
            if time.time() - started > self.max_seconds:
                return self._result(False, "Stopped: time budget exceeded.", step, transcript, "timeout")

            prompt = transcript + "\nASSISTANT:"
            try:
                raw = self.model_fn(prompt)
            except Exception as exc:  # model/backend failure must be visible
                self._log({"step": step, "error": f"{type(exc).__name__}: {exc}"})
                return self._result(False, f"Model error: {exc}", step, transcript, "model_error")

            reply = protocol.parse_reply(raw, names)

            if reply.kind == "invalid":
                repair = protocol.repair_message(reply.error, names)
                transcript += f"\nASSISTANT: {raw.strip()[:400]}\nOBSERVATION: {repair}\n"
                self._log({"step": step, "invalid": reply.error, "raw": raw[:600]})
                continue

            if reply.kind == "final":
                if used_web and "http" not in reply.text and not nudged_citation:
                    nudged_citation = True
                    transcript += (
                        f"\nASSISTANT: <final>{reply.text}</final>\n"
                        "OBSERVATION: CITE REQUIRED: you used the web; include the source "
                        "url in your <final>, or state that you did not use it.\n"
                    )
                    self._log({"step": step, "citation_required": True})
                    continue
                transcript += f"\nASSISTANT: <final>{reply.text}</final>\n"
                self._log({"step": step, "final": reply.text})
                return self._result(True, reply.text, step, transcript, "final")

            assert reply.kind == "tool"
            call = reply.name + "|" + json.dumps(reply.args, sort_keys=True)
            repeats = repeats + 1 if call == last_call else 0
            last_call = call

            if reply.name == "finish":
                summary = str(reply.args.get("summary") or "done")
                transcript += f"\nASSISTANT: <tool>{json.dumps(reply.args)[:300]}</tool>\nOBSERVATION: finished\n"
                self._log({"step": step, "finish": summary})
                return self._result(True, summary, step, transcript, "finish")

            observation = self.toolbox.execute(reply.name, reply.args)
            if reply.name in {"web_search", "fetch_url"} and not observation.startswith(
                ("DENIED", "WEB ERROR")
            ):
                used_web = True
            transcript += (
                f'\nASSISTANT: <tool>{{"name": "{reply.name}"}}</tool>'
                f"\nOBSERVATION: {observation[:1_500]}\n"
            )
            self._log({"step": step, "tool": reply.name, "args": reply.args,
                       "observation": observation})

            if repeats >= 2:
                transcript += ("OBSERVATION: you have called the same tool with the same "
                               "args twice; try something different or finish.\n")
            if len(transcript) > 14_000:
                transcript = transcript[:5_000] + "\n... [earlier steps omitted]\n" + transcript[-8_000:]

        return self._result(False, "Stopped: step budget exhausted.", self.max_steps, transcript, "max_steps")

    def _result(self, ok: bool, final: str, steps: int, transcript: str, reason: str) -> AgentResult:
        return AgentResult(
            success=ok,
            final=final,
            steps=steps,
            transcript=transcript,
            files_changed=sorted(self.toolbox.changed),
            stopped_reason=reason,
        )

    def _log(self, record: dict) -> None:
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            pass
