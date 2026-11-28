# SILK development roadmap

This roadmap records implemented work separately from research goals. A feature is complete only when it is in the repository and covered by tests.

## Milestone 0 — transparent project foundation (complete)

- [x] Public project description and initial architecture documents.
- [x] Provider-neutral model adapter interface.
- [x] SQLite task and event persistence.
- [x] Bounded agent loop with strict output protocol.
- [x] Tool allowlist and approval gate for a local write operation.
- [x] Starter runtime tests.

## Milestone 1 — SILK-owned reasoning and local inference v0.2 (implemented)

- [x] Add a project-owned reasoning controller with analysis, critique, and synthesis stages.
- [x] Define strict structured schemas for each stage.
- [x] Validate stage outputs, confidence bounds, and bounded list and text sizes.
- [x] Surface assumptions, uncertainty, critique findings, and proposed verification checks.
- [x] Add a local Ollama adapter restricted to loopback addresses.
- [x] Make local inference the default and hosted compatibility an explicit opt-in.
- [x] Add a reasoning CLI command and offline unit tests.
- [x] Document that model-generated critique is not independent verification.
- [ ] Run and publish a repeatable reasoning benchmark on selected local models.

## Milestone 2 — reasoning reliability and verification

- [x] Add bounded deterministic checks for exact text, substring, regex, JSON validity, and numeric equality.
- [x] Add batch verification summaries and tests.
- [x] Document verification limitations and scope.

## Milestone 2 — reasoning reliability and verification

- [ ] Add deterministic benchmark tasks with answer keys and repeat trials.
- [ ] Add an independent verifier for calculations, structured constraints, and checkable outputs.
- [ ] Add structured run telemetry and token/time accounting.
- [ ] Add safe retry/backoff for transient local-server failures.
- [ ] Add cancellation, checkpoints, and improved recovery.
- [ ] Test malformed outputs, model timeouts, corrupted state, and repeated runs.
- [ ] Compare candidate local models under identical prompts, hardware, and budgets.

## Milestone 3 — long-horizon task management and memory

- [ ] Explicit plans and subtask objects with dependencies.
- [ ] Checkpointed execution and bounded resumability across sessions.
- [ ] Memory retrieval with provenance, timestamps, and user-controlled deletion.
- [ ] Context summarization with source references and contradiction checks.
- [ ] Human review checkpoints for high-impact decisions.

## Milestone 4 — safety and extensibility

- [ ] Sandboxed tool workers with resource and network restrictions.
- [ ] Fine-grained permission scopes and per-task capability grants.
- [ ] Prompt-injection and data-exfiltration test suites.
- [ ] Audit log export and reproducible run traces.
- [ ] Third-party security review before enabling higher-impact tools.

## Milestone 5 — SILK model research

This is the separate path toward training SILK's own model. It is not implemented in v0.2.

- [ ] Define target tasks, capability boundaries, and model-size goals.
- [ ] Publish a data-sourcing and data-rights policy.
- [ ] Build a deduplicated, documented training corpus and held-out evaluation sets.
- [ ] Select tokenizer, architecture, training objective, and reproducible training stack.
- [ ] Estimate GPU memory, training time, and budget before starting a run.
- [ ] Train a small experimental model and save complete experiment metadata.
- [ ] Evaluate against fixed baselines for reasoning, calibration, tool use, and safety.
- [ ] Publish limitations and failed experiments as well as successful results.

Do not describe SILK as a newly trained foundation model until reproducible training artifacts and independent evaluations exist.
