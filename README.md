# SILK Agent Framework

**SILK** is a modular Python agent framework designed for:
- **100% Local or Hybrid Model Execution**: Run open-weights models locally via **Ollama** (no external APIs) or route to **Gemini 4** (`google-genai`).
- **Persistent Long-Term Tasks & Memory**: SQLite-backed task queue with step checkpoints and long-term episodic memory (`silk_data/silk.db`).
- **MCP (Model Context Protocol) Tools**: Built-in stdio JSON-RPC 2.0 MCP client (`mcp_servers.json`) so SILK can discover and call external tools.
- **Video Generation**: Generate clips (`3s`–`15s`) using `gemini-omni-1.2-flash` when a Gemini backend is configured.

## Quick Start

1. **Check your environment:**
   ```powershell
   python -m silk doctor
   ```

2. **Run 100% locally with Ollama (no APIs, 8GB RAM friendly):**
   Install [Ollama](https://ollama.com), pull a lightweight model (e.g., `ollama pull qwen2.5:1.5b`), and run:
   ```powershell
   python -m silk chat
   ```

3. **Optional — Enable Gemini & Video Generation:**
   ```powershell
   pip install -e ".[gemini]"
   $env:SILK_PROVIDER="gemini"
   $env:GEMINI_API_KEY="your-api-key"
   python -m silk video "A golden retriever running through autumn leaves" --duration 5 --output media/dog.mp4
   ```

4. **Long-Term Tasks:**
   ```powershell
   python -m silk task add "Research & summarize local MCP setup" --goal "Inspect mcp_servers.example.json and produce a checklist"
   python -m silk task list
   python -m silk task run 1
   ```

5. **Run Tests:**
   ```powershell
   python -m unittest discover -s tests -v
   ```
