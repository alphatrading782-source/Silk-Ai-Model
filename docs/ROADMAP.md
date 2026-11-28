# SILK development roadmap

This roadmap distinguishes implemented engineering from research targets. A feature is complete only when it is present in the repository and covered by tests.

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

## Milestone 2 — deterministic verification and benchmark scaffold v0.3 (implemented)

- [x] Add bounded deterministic checks for exact text, substring, regex, JSON validity, and numeric equality.
- [x] Add batch verification summaries and tests.
- [x] Add a versioned smoke-test suite with deterministic answer checks.
- [x] Add a repeatable benchmark runner with trial counts, category summaries, and machine-readable JSON reports.
- [x] Document limitations: this smoke test does not measure general intelligence or prove broad factual correctness.

## Milestone 3 — reasoning reliability and stronger evaluations

- [ ] Expand task suites for mathematics, code, knowledge, multi-step planning, tool use, calibration, and safety.
- [ ] Add held-out benchmark sets, contamination controls, repeat-trial variance, and confidence intervals.
- [ ] Add an independent verifier for calculations, structured constraints, and checkable outputs.
- [ ] Add structured run telemetry and token/time accounting.
- [ ] Add safe retry/backoff for transient local-server failures.
- [ ] Add cancellation, checkpoints, and improved recovery.
- [ ] Compare local model candidates under identical prompts, hardware, context, and resource budgets.

## Milestone 4 — long-horizon task management and memory

- [ ] Explicit plans and subtask objects with dependencies.
- [ ] Checkpointed execution and bounded resumability across sessions.
- [ ] Memory retrieval with provenance, timestamps, and user-controlled deletion.
- [ ] Context summarization with source references and contradiction checks.
- [ ] Human review checkpoints for high-impact decisions.

## Milestone 5 — safety and extensibility

- [ ] Sandboxed tool workers with resource and network restrictions.
- [ ] Fine-grained permission scopes and per-task capability grants.
- [ ] Prompt-injection and data-exfiltration test suites.
- [ ] Audit log export and reproducible run traces.
- [ ] Third-party security review before enabling higher-impact tools.

## Milestone 6 — train the SILK foundation model

This is the long-term research path toward SILK's own trained model weights. It is not implemented yet.

- [ ] Define target capabilities, model-size experiments, and hardware constraints.
- [ ] Publish a data-sourcing, licensing, privacy, and retention policy.
- [x] Add a bounded streaming TinyStories sample-preparation utility with explicit CDLA-Sharing-1.0 acknowledgement and source/licence metadata.
- [x] Add a Windows first-run script for dependency setup, dataset preparation, and CPU training.
- [ ] Build a broader documented, deduplicated corpus with provenance and held-out evaluation data.
- [ ] Design and test a tokenizer for the target corpus and language mix.
- [x] Implement a small byte-level decoder-only Transformer with causal attention, next-token loss, and a tested forward path.
- [x] Add a bounded CPU trainer with gradient accumulation, train/validation loss, and atomic model/optimizer checkpoint output.
- [x] Record the owner-provided laptop hardware profile and use conservative CPU-first settings.
- [ ] Benchmark training throughput, peak memory, and repeatability on the owner\u2019s actual laptop.
- [ ] Profile training throughput, memory, storage, and cost on the actual local machine.
- [ ] Scale pretraining only after a measured compute and data-feasibility review.
- [ ] Add supervised post-training and safety evaluation.
- [ ] Build local inference and test quantization quality/performance trade-offs.
- [ ] Publish reproducible comparisons against appropriately selected external models.

Do not describe SILK as a newly trained foundation model until reproducible training artifacts, checkpoint provenance, and evaluation reports exist. Do not claim frontier-level performance without controlled, repeatable evidence.
