# SILK architecture (v0.1 foundation)

## Scope

This repository currently contains an experimental **agent runtime**, not a trained foundation model. It provides a small, inspectable base for testing persistent tasks and safety controls before expanding the system.

## Components

1. **Model adapter** — a narrow interface that accepts conversation messages and returns text. The included adapter targets OpenAI-compatible chat-completions APIs. Provider choice is configuration, not runtime policy.
2. **Protocol parser** — accepts only a strict JSON response shape: `final` or `tool_call`. Invalid output stops the task safely.
3. **Tool registry** — an explicit allowlist. A model cannot invoke arbitrary Python, shell commands, filesystem paths, or network endpoints.
4. **Risk policy** — tools are read-only or approval-required. Approval-required operations pause and persist the exact tool name and arguments until a human approves or denies them.
5. **SQLite state store** — persists task status, messages, event history, and a small local notes store. Tasks can be resumed after process exit.
6. **Bounded runtime** — limits iterations and wall-clock time for each invocation. A paused task can be resumed explicitly.

## Task lifecycle

`pending -> running -> awaiting_approval -> running -> completed`

A run may also end in `paused` (budget reached) or `failed` (provider/protocol failure). A denied approval returns a denial result to the model; it does not execute the requested action.

## Current tools

- `list_notes` — read-only local note listing.
- `read_note` — read-only local note lookup.
- `write_note` — local note write; requires explicit human approval.

These tools are intentionally narrow starter examples. They are not general-purpose web, shell, or computer-use capabilities.
