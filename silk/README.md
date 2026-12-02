# SILK AI Framework

Local-only AI model + agent framework.

- 25.3M parameters, runs on CPU (8-32GB RAM)
- No Ollama, no cloud APIs, no GPU needed
- Full package: `python -m silk.silk_advanced ask "question"`
- Includes: model, memory, agent, MCP servers, tasks

## Quick Start

```bash
cd D:\Silk
python -m silk.silk_advanced ask "What is SILK?"
```

## Repository Structure

- `silk/` - Python package source
- `silk_data_medium/` - Trained model checkpoints
- `data/` - Training corpus
- `skills/` - Additional skills (ui-ux-pro-max-skill)
- `public/` - Desktop UI assets
```