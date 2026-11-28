# SILK

**A research project exploring reliable, safety-oriented long-horizon AI systems.**

SILK's long-term vision is to investigate how AI systems can plan, retain useful context, execute multi-step tasks, detect failures, and recover while remaining controllable and subject to human oversight.

> **Status:** early-stage research and engineering. This repository currently contains an experimental agent runtime foundation. It does not contain trained model weights and does not yet demonstrate frontier-level intelligence or reliable unattended autonomy.

## What this repository contains today

- A model-provider interface, with an OpenAI-compatible chat-completions adapter.
- A strict JSON protocol for final answers and tool requests.
- A persistent SQLite store for tasks, messages, events, and notes.
- A bounded execution loop with iteration and time limits.
- An explicit tool allowlist.
- Human approval before the included state-changing note tool runs.
- A small unit-test suite and an offline demo.

## What SILK is aiming to explore

- Long-horizon planning and task decomposition.
- Persistent, user-controllable memory.
- Context retention and provenance-aware retrieval.
- Error detection, recovery, and calibrated uncertainty.
- Permission-scoped tools and layered safeguards.
- Reproducible evaluations of reasoning and task reliability.

These are research goals, not claims that every capability is already implemented.

## Quick start

Requires Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
python -m pip install -e ".[dev]"
pytest
```

Copy `.env.example` to `.env` and export the values in your shell. The runtime reads environment variables; it does not automatically load `.env` files.

```bash
export SILK_API_KEY="your-provider-key"
export SILK_BASE_URL="https://api.openai.com/v1"
export SILK_MODEL="your-model-name"
export SILK_DB_PATH=".silk/silk.sqlite3"

silk run "Read the project notes and summarize what is known about SILK."
```

On Windows PowerShell:

```powershell
$env:SILK_API_KEY = "your-provider-key"
$env:SILK_BASE_URL = "https://api.openai.com/v1"
$env:SILK_MODEL = "your-model-name"
$env:SILK_DB_PATH = ".silk/silk.sqlite3"
silk run "Read the project notes and summarize what is known about SILK."
```

SILK prints a task ID. A task that reaches its iteration/time budget can be resumed with:

```bash
silk resume YOUR-TASK-ID
```

## Offline demo

The demo uses a scripted fake model, so it does not need an API key or network access:

```bash
PYTHONPATH=src python examples/offline_demo.py
```

It demonstrates that `write_note` pauses for approval before the database is changed.

## Safety model

The model cannot call arbitrary Python, run shell commands, or access the network through this runtime. It can only request tools registered in the allowlist. The starter `write_note` tool requires an explicit human approval. See [docs/SAFETY.md](docs/SAFETY.md) for limitations and future requirements.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Safety principles and limitations](docs/SAFETY.md)
- [Development roadmap](docs/ROADMAP.md)
- [Contributing](CONTRIBUTING.md)

## Research integrity

SILK's performance should be reported through reproducible tests and public evaluations. Do not describe it as more intelligent than a named frontier model without a defined benchmark, comparable test conditions, and published results.

## License

A repository license has not yet been selected by the project owner. Until a license is added, do not assume that the code may be reused, redistributed, or modified. Choose and add a license before inviting outside contributions.
