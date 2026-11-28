# Changelog

## 0.3.0 — deterministic verification and benchmark scaffold

- Added bounded deterministic checks for exact text, substring, regex, JSON validity, and numeric equality.
- Added batch verification summaries.
- Added a versioned core smoke-test dataset and repeatable benchmark runner.
- Added category-level scores, elapsed-time reporting, repeated trials, and JSON report output.
- Added a from-scratch model research plan covering data, tokenizer, architecture, pretraining, post-training, deployment, and evaluation.
- Clarified that the benchmark is a development smoke test and that SILK does not yet have its own trained foundation-model weights.

## 0.2.0 — SILK-owned reasoning and local inference

- Added a structured three-stage reasoning controller: analysis, critique, and synthesis.
- Added strict schemas, bounded outputs, confidence validation, and explicit reasoning result statuses.
- Added an Ollama adapter restricted to loopback addresses and configured to bypass environment proxies.
- Made local inference the default; hosted OpenAI-compatible mode now requires explicit selection.
- Added silk reason / silk think commands.
- Added reasoning and local-adapter tests and updated architecture, local setup, evaluation, and roadmap documentation.
- Clarified that SILK does not yet contain its own trained model weights and that reasoning summaries are not independent verification.

## 0.1.0 — initial runtime foundation

- Added provider-neutral model adapter interface and OpenAI-compatible HTTP adapter.
- Added strict response parsing for final messages and allowlisted tool requests.
- Added SQLite persistence for tasks, messages, events, and notes.
- Added bounded runtime loop, task resumption, and human approval for local writes.
- Added architecture, safety, roadmap, and contribution documentation.
- Added starter protocol, runtime, and persistence tests.
