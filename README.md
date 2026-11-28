# SILK

A research project exploring reliable, safety-oriented long-horizon AI systems.

SILK aims to develop its own reasoning architecture, memory, task orchestration, and ultimately its own trained language model. This repository is early-stage research. It now includes an experimental decoder-only Transformer and an optional CPU training path, but SILK has not yet produced a trained general-purpose assistant or demonstrated frontier-model-level capability.

## What this repository contains

- A provider-neutral model adapter interface.
- A loopback-only Ollama adapter for local inference (default).
- An optional OpenAI-compatible adapter, enabled only by explicit configuration.
- A three-stage reasoning pipeline: analysis, critique, and synthesis.
- Deterministic verification checks and a repeatable reasoning benchmark scaffold.
- An experimental byte-level decoder-only Transformer initialized from random weights.
- An optional CPU trainer that saves model and optimizer checkpoints.
- A persistent SQLite store for tasks, messages, events, and notes.
- A bounded agent loop with an explicit tool allowlist and human approval for the included write tool.
- Unit tests and an offline runtime demo.

## Quick start: local inference

Requires Python 3.10 or newer and a running Ollama installation.

1. Install and start Ollama.
2. Pull a local model that fits your machine:

       ollama pull YOUR_MODEL_NAME

3. Create and activate a Python environment, then install SILK:

       python -m venv .venv
       .venv\Scripts\activate
       python -m pip install -e ".[dev]"

4. Set the local model name in Windows PowerShell:

       $env:SILK_MODEL_BACKEND = "ollama"
       $env:SILK_LOCAL_MODEL = "YOUR_MODEL_NAME"

5. Run SILK's reasoning pipeline:

       silk reason "Explain how to organize a small research project."

   The pipeline performs analysis, critique, and synthesis, then prints a structured JSON result. The command alias is:

       silk think "Explain how to organize a small research project."

6. Run the local reasoning benchmark:

       python -m silk.reasoning.benchmark --trials 3 --output reports/local-run.json

   The included suite is a smoke test, not a general-intelligence benchmark.

## Train the first SILK model prototype

The first independent model experiment is a randomly initialized, byte-level, decoder-only Transformer. Its default configuration has approximately **4.9 million parameters**, 6 layers, width 256, 4 attention heads, and a context length of 128.

On the project owner's laptop (i7-1165G7, 16 GB RAM, Intel Iris Xe), training is deliberately CPU-only. This avoids relying on unvalidated integrated-GPU acceleration.

Install the optional training dependencies in a virtual environment:

       python -m pip install -e ".[dev,training]"

Prepare a small training corpus using the dataset helper. TinyStories is a synthetic short-story dataset designed for small-language-model research. Its Hugging Face card lists the CDLA-Sharing-1.0 agreement; read [the agreement](https://cdla.dev/sharing-1-0/) before using the data. The helper requires an explicit `--accept-license` acknowledgement, streams examples, saves a licence/provenance metadata file, and defaults to an 8 MiB sample rather than downloading the full dataset.

       python -m pip install -e ".[data,training]"
       silk-prepare-tinystories --accept-license --max-bytes 8388608

This writes `data/training/tinystories.txt` and `data/training/tinystories.txt.metadata.json`. The data folder is ignored by Git. Preserve the metadata and follow the dataset terms if you publish any received or enhanced data.

Then train the model:

       silk-train --data data/training/tinystories.txt --steps 200 --output checkpoints/silk-tiny-cpu.pt

**Windows one-command option:** After reviewing the licence, you can run the setup, data preparation, and first training run through the PowerShell helper:

       powershell -ExecutionPolicy Bypass -File .\scripts\train_first_model.ps1 -AcceptTinyStoriesLicense

This creates a local `.venv`, installs the optional dependencies, prepares the 8 MiB sample, and starts 200 CPU training steps. It can be adjusted with `-TrainingSteps` and `-CorpusBytes`. The flag is your explicit acknowledgement; do not pass it before reading the agreement.

The resulting model will initially learn patterns in short English stories. It will not learn broad knowledge or become a ChatGPT-like assistant from this dataset. For details, see [docs/DATASETS.md](docs/DATASETS.md).


The trainer uses four CPU threads, a small batch, gradient accumulation, a 90/10 train/validation split, and a 32 MiB corpus-size cap. It prints training and validation loss and writes a checkpoint containing the model configuration, weights, optimizer state, tokenizer identifier, and experiment metadata.

**This is a pipeline and architecture experiment, not a useful ChatGPT replacement.** A small corpus will overfit, and byte-level modeling is a deliberately simple first tokenizer. A tiny model trained on one laptop will not approach frontier capability. The next steps are to validate throughput and memory, establish data provenance, improve tokenization, and scale experiments only when compute permits.

See [docs/HARDWARE_PROFILE.md](docs/HARDWARE_PROFILE.md) and [docs/MODEL_RESEARCH_PLAN.md](docs/MODEL_RESEARCH_PLAN.md).

## Reasoning architecture

The reasoning controller is owned by SILK and uses three explicit stages:

1. Analysis builds a structured representation of known facts, assumptions, unknowns, approach, and success criteria.
2. Critique checks for gaps, contradictions, and risks.
3. Synthesis produces an answer, uncertainty summary, confidence estimate, and suggested verification checks.

The stage sequence, schemas, result statuses, and validation live in this repository. The local model generates language for each stage. The critique uses the same configured model and is not an independent factual verifier. The reported verification status remains not_verified until checks are actually run.

See docs/REASONING.md, docs/VERIFICATION.md, docs/ARCHITECTURE.md, and docs/ROADMAP.md.

## Local model and data boundary

The default backend is Ollama at http://127.0.0.1:11434. The adapter accepts only loopback hosts and disables environment proxy settings for local requests. SILK does not download weights automatically.

An OpenAI-compatible backend is available only when SILK_MODEL_BACKEND=openai-compatible is set explicitly. That mode may send prompts to the configured server and should not be used for strict local-only workloads.

The experimental SILK Transformer has its own randomly initialized weights and CPU trainer; it is not yet integrated as a general-purpose replacement for the Ollama inference adapter.

## Existing runtime safety controls

The model cannot call arbitrary Python, run shell commands, or access arbitrary network endpoints through the runtime. It can only request registered tools. The starter write_note tool requires human approval. Each runtime invocation has iteration and time budgets.

These controls are an initial engineering layer, not a complete safety guarantee. See docs/SAFETY.md.

## Development

Install the standard development dependencies and run the full test suite:

    python -m pip install -e ".[dev]"
    pytest -q

To run the optional Transformer tests and CPU trainer, install the `training` extra as well:

    python -m pip install -e ".[dev,training]"
    pytest -q tests/test_byte_tokenizer.py tests/test_tiny_transformer.py

Run the deterministic offline demo:

    PYTHONPATH=src python examples/offline_demo.py

## Research integrity

SILK performance must be reported through reproducible tests and evaluations. Do not describe it as more intelligent than a named model without a defined benchmark, comparable test conditions, and published results. Record the exact model identifier, benchmark version, prompts, hardware, and inference settings for every comparison.

## License

A repository license has not yet been selected by the project owner. Until a license is added, do not assume that the code may be reused, redistributed, or modified.
