"""Configuration loader for SILK."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _load_dotenv(dotenv_path: Path) -> None:
    """Load simple KEY=VALUE pairs from a .env file without overriding existing env vars."""
    if not dotenv_path.is_file():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(slots=True)
class SilkConfig:
    """Runtime configuration for SILK."""

    provider: str
    ollama_model: str
    ollama_url: str
    gemini_model: str
    gemini_api_key: str | None
    data_dir: Path
    mcp_config_path: Path
    max_task_steps: int = 12

    @classmethod
    def from_env(cls, root_dir: Path | None = None) -> SilkConfig:
        """Build configuration from environment variables and optional .env file."""
        base = root_dir or Path.cwd()
        _load_dotenv(base / ".env")

        data_dir = Path(os.environ.get("SILK_DATA_DIR", "silk_data"))
        if not data_dir.is_absolute():
            data_dir = base / data_dir

        mcp_path = Path(os.environ.get("SILK_MCP_CONFIG", "mcp_servers.json"))
        if not mcp_path.is_absolute():
            mcp_path = base / mcp_path

        return cls(
            provider=os.environ.get("SILK_PROVIDER", "ollama").strip().lower(),
            ollama_model=os.environ.get("SILK_OLLAMA_MODEL", "qwen2.5:1.5b").strip(),
            ollama_url=os.environ.get("SILK_OLLAMA_URL", "http://localhost:11434").rstrip("/"),
            gemini_model=os.environ.get("SILK_GEMINI_MODEL", "gemini-4-hydrogen").strip(),
            gemini_api_key=os.environ.get("GEMINI_API_KEY") or None,
            data_dir=data_dir,
            mcp_config_path=mcp_path,
        )

    @property
    def db_path(self) -> Path:
        return self.data_dir / "silk.db"
