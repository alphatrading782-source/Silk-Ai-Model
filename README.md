# SILK

A research project exploring reliable, safety-oriented long-horizon AI systems.

SILK aims to develop its own reasoning architecture, memory, task orchestration, and eventually its own trained language model. This repository is early-stage research and engineering. Version 0.3 adds deterministic answer checks and a repeatable local benchmark scaffold. SILK does not yet contain SILK-trained foundation-model weights and has not demonstrated frontier-model-level capability.

## What this repository contains

- A provider-neutral model adapter interface.
- A loopback-only Ollama adapter for local inference (default).
- An optional OpenAI-compatible adapter, enabled only by explicit configuration.
- A three-stage reasoning pipeline: analysis, critique, and synthesis.
- Strict JSON schema validation and bounded input/output sizes for reasoning stages.
- Deterministic verification checks (exact match, substring, regex, JSON validity, numeric equality).
- A repeatable benchmark runner and a small deterministic smoke-test suite.
- A persistent SQLite store for tasks, messages, events, and notes.
- A bounded agent loop with an explicit tool allowlist.
- Human approval before the included state-changing note tool runs.
- Unit tests and an offline runtime demo.

## Quick start: local inference

Requires Python 3.10 or newer and a running Ollama installation.

1. Install and start Ollama.
2. Pull a local model that fits your machine:

       ollama pull YOUR_MODEL_NAME

3. Create and activate a Python environment, then install SILK:

       python -m venv .venv
       source .venv/bin/activate
       python -m pip install -e ".[dev]"

   On Windows, activate with:

       .venv\Scripts\activate

4. Set the local model name:

   macOS/Linux:

       export SILK_MODEL_BACKEND=ollama
       export SILK_LOCAL_MODEL=YOUR_MODEL_NAME

   Windows PowerShell:

       $env:SILK_MODEL_BACKEND = "ollama"
       $env:SILK_LOCAL_MODEL = "YOUR_MODEL_NAME"

5. Run SILK's reasoning pipeline:

       silk reason "Explain how to organize a small research project."

   The pipeline performs analysis, critique, and synthesis, then prints a structured JSON result. The command alias is:

       silk think "Explain how to organize a small research project."

6. Run a local benchmark:

       python -m silk.reasoning.benchmark --trials 3 --output reports/local-run.json

   The runner uses the configured local model by default. It reports deterministic check scores and elapsed time. The included suite is a smoke test, not a general-intelligence benchmark.

7. Run a persistent agent task:

       silk run "Read the project notes and summarize what is known about SILK."

See docs/LOCAL_MODELS.md for model setup, settings, and limitations.

## Reasoning architecture

The reasoning controller is owned by SILK and uses three explicit stages:

1. Analysis builds a structured representation of known facts, assumptions, unknowns, approach, and success criteria.
2. Critique checks for gaps, contradictions, and risks.
3. Synthesis produces an answer, uncertainty summary, confidence estimate, and suggested verification checks.

The stage sequence, schemas, result statuses, and validation live in this repository. The local model generates language for each stage. The critique uses the same configured model and is not an independent factual verifier. The reported verification status remains not_verified until checks are actually run.

See docs/REASONING.md, docs/VERIFICATION.md, docs/MODEL_RESEARCH_PLAN.md, and docs/ARCHITECTURE.md.

## Local model and data boundary

The default backend is Ollama at http://127.0.0.1:11434. The adapter accepts only loopback hosts and disables environment proxy settings for local requests. SILK does not download weights automatically.

An OpenAI-compatible backend is available only when SILK_MODEL_BACKEND=openai-compatible is set explicitly. That mode may send prompts to the configured server and should not be used for strict local-only workloads.

## Existing runtime safety controls

The model cannot call arbitrary Python, run shell commands, or access arbitrary network endpoints through the runtime. It can only request registered tools. The starter write_note tool requires human approval. Each runtime invocation has iteration and time budgets.

These controls are an initial engineering layer, not a complete safety guarantee. See docs/SAFETY.md.

## Project direction

The selected development direction is:

- Intelligence approach: develop SILK-owned reasoning and ultimately SILK's own trained model weights.
- First capability priority: reasoning and problem solving.
- Deployment: local-first inference.

The long-term research target is to become competitive with leading general-purpose models on clearly defined tasks. This is an aspiration, not a claim about current capability. A reasoning controller around an existing model is not the same as a SILK-trained foundation model. Training from scratch requires a documented data pipeline, tokenizer, model architecture, compute plan, reproducible experiments, held-out evaluations, and safety testing. See docs/MODEL_RESEARCH_PLAN.md and docs/ROADMAP.md.

## Development

Install development dependencies and run:

    python -m pip install -e ".[dev]"
    pytest -q

Run the deterministic offline demo:

    PYTHONPATH=src python examples/offline_demo.py

## Research integrity

SILK performance must be reported through reproducible tests and evaluations. Do not describe it as more intelligent than a named model without a defined benchmark, comparable test conditions, and published results. Record the exact model identifier, benchmark version, prompts, hardware, and inference settings for every comparison.

## License

A repository license has not yet been selected by the project owner. Until a license is added, do not assume that the code may be reused, redistributed, or modified.
