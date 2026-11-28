# SILK architecture (v0.2)

## Scope

SILK is an experimental reasoning controller and agent runtime, not a trained foundation model. The current milestone makes its reasoning stages explicit and defaults to local inference. SILK does not yet contain its own trained language-model weights.

## Components

1. **Model adapter** — a narrow interface that accepts conversation messages and returns text. Ollama local inference is the default and is restricted to loopback addresses. An OpenAI-compatible adapter is available only through explicit configuration.
2. **Reasoning engine** — a SILK-owned three-stage controller that performs analysis, critique, and synthesis. It validates exact JSON schemas and produces structured decision artefacts.
3. **Protocol parser** — accepts only the runtime's strict JSON response shapes: final or tool_call. Invalid output stops the task safely.
4. **Tool registry** — an explicit allowlist. A model cannot invoke arbitrary Python, shell commands, filesystem paths, or network endpoints.
5. **Risk policy** — tools are read-only or approval-required. Approval-required operations pause and persist the exact tool name and arguments until a human approves or denies them.
6. **SQLite state store** — persists task status, messages, event history, and a small local notes store. Tasks can be resumed after process exit.
7. **Bounded runtime** — limits iterations and wall-clock time for each invocation. A paused task can be resumed explicitly.

## Reasoning pipeline

The command silk reason (alias silk think) runs:

- **Analysis:** known facts, assumptions, unknowns, proposed approach, and success criteria.
- **Critique:** issues, missing information, contradictions, risk level, and a verdict.
- **Synthesis:** answer, concise reasoning summary, assumptions, uncertainties, confidence estimate, and suggested verification checks.

The result uses ready, needs_input, and blocked statuses. ready means the response was assembled; it does not mean it was independently verified or that an external task was completed. Suggested verification checks remain marked not_verified.

The critique uses the same model adapter as analysis and synthesis. It is not an independent verifier and must not be presented as proof.

## Task lifecycle

pending -> running -> awaiting_approval -> running -> completed

A run may also end in paused (budget reached) or failed (provider/protocol failure). A denied approval returns a denial result to the model; it does not execute the requested action.

## Current tools

- list_notes — read-only local note listing.
- read_note — read-only local note lookup.
- write_note — local note write; requires explicit human approval.

These tools are intentionally narrow starter examples. They are not general-purpose web, shell, or computer-use capabilities.

## Boundaries and next work

The reasoning controller currently makes three model calls, uses bounded schemas, and does not execute actions. The next engineering work is deterministic reasoning evaluation, an independent verifier, better telemetry/recovery, and long-horizon planning. Training model weights is a separate research effort.
