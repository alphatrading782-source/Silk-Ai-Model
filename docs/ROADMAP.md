# SILK development roadmap

This roadmap describes intended work. Items are not implemented unless marked complete.

## Milestone 0 — transparent project foundation

- [x] Public project description and initial architecture documents.
- [x] Provider-neutral model adapter interface.
- [x] SQLite task and event persistence.
- [x] Bounded agent loop with strict output protocol.
- [x] Tool allowlist and approval gate for a local write operation.
- [x] Starter unit tests.

## Milestone 1 — reliability and observability

- [ ] Structured run telemetry and token/cost accounting.
- [ ] Retry policy with exponential backoff for transient provider failures.
- [ ] Task checkpoints and explicit cancellation.
- [ ] Better schema validation for every tool.
- [ ] Evaluation harness for task completion, tool correctness, and failure recovery.
- [ ] Tests for malformed responses, timeouts, duplicate approvals, and corrupted state.

## Milestone 2 — long-horizon task management

- [ ] Explicit plan and subtask objects with dependencies.
- [ ] Checkpointed execution and bounded resumability across sessions.
- [ ] Memory retrieval with provenance, timestamps, and user-controlled deletion.
- [ ] Context summarization with source references and contradiction checks.
- [ ] Human review checkpoints for high-impact decisions.

## Milestone 3 — safety and extensibility

- [ ] Sandboxed tool workers with resource and network restrictions.
- [ ] Fine-grained permission scopes and per-task capability grants.
- [ ] Prompt-injection and data-exfiltration test suites.
- [ ] Audit log export and reproducible run traces.
- [ ] Third-party security review before enabling higher-impact tools.

## Milestone 4 — model research

- [ ] Define target tasks and reproducible baseline evaluations.
- [ ] Compare candidate open and hosted models under identical budgets.
- [ ] Evaluate planning, memory, calibration, and recovery separately.
- [ ] Decide whether SILK should train a model, adapt an existing model, or remain a model-agnostic system.

A milestone should be marked complete only after implementation and tests are merged. Do not claim that the runtime itself is a new trained language model.
