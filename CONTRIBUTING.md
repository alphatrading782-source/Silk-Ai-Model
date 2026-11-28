# Contributing to SILK

Thank you for your interest in SILK. The project is early-stage; focused, testable contributions are especially helpful.

## Before opening a pull request

1. Open an issue describing the problem or proposed change.
2. Keep pull requests small and explain the design trade-offs.
3. Add tests for behavior changes, especially around task persistence and tool permissions.
4. Update documentation when behavior or safety assumptions change.
5. Never include API keys, personal data, local database files, or other secrets.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
python -m pip install -e ".[dev]"
pytest
```

## Safety-sensitive changes

New tools must be explicitly registered and include a risk classification. Tools that modify local or external state must require human approval by default. Do not add general shell execution, arbitrary code execution, unrestricted filesystem access, or unrestricted network access as a convenience feature.

## Project status

SILK is experimental. Please avoid presenting roadmap items as completed capabilities.
