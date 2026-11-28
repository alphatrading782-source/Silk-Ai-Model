"""Model adapter abstractions for hosted-compatible and local inference."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from urllib.parse import urlsplit
from typing import Protocol


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str


class ModelAdapter(Protocol):
    def complete(self, messages: list[ChatMessage]) -> str: ...


class OpenAICompatibleAdapter:
    """Minimal standard-library adapter for chat-completions-compatible APIs."""

    def __init__(self, *, api_key: str, base_url: str, model: str, timeout: float = 60.0):
        if not api_key.strip():
            raise ValueError("api_key cannot be empty")
        if not model.strip():
            raise ValueError("model cannot be empty")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def complete(self, messages: list[ChatMessage]) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": item.role, "content": item.content} for item in messages],
            "temperature": 0.2,
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read(5_000_000)
        except urllib.error.HTTPError as exc:
            detail = exc.read(2000).decode("utf-8", errors="replace")
            raise RuntimeError(f"Model provider returned HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"Model provider request failed: {exc}") from exc

        try:
            data = json.loads(body)
            content = data["choices"][0]["message"]["content"]
            if not isinstance(content, str):
                raise TypeError("content is not text")
            return content
        except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("Model provider returned an unexpected response shape.") from exc


class OllamaLocalAdapter:
    """Chat adapter that only permits an Ollama service on the local loopback host."""

    _LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}

    def __init__(
        self,
        *,
        model: str,
        base_url: str = "http://127.0.0.1:11434",
        timeout: float = 120.0,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model cannot be empty")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        try:
            parsed = urlsplit(base_url)
            host = parsed.hostname
            _ = parsed.port
        except ValueError as exc:
            raise ValueError("Ollama base_url must be a valid loopback URL.") from exc
        if (
            parsed.scheme != "http"
            or host not in self._LOOPBACK_HOSTS
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path not in {"", "/"}
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError(
                "Ollama base_url must use HTTP on a loopback address "
                "(127.0.0.1, localhost, or ::1) with no extra path."
            )
        self.base_url = f"http://{parsed.netloc}".rstrip("/")
        self.model = model.strip()
        self.timeout = timeout

    def complete(self, messages: list[ChatMessage]) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": item.role, "content": item.content} for item in messages],
            "stream": False,
            "options": {"temperature": 0.2},
        }
        request = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        try:
            # Ignore environment proxy settings: local model traffic must stay local.
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(request, timeout=self.timeout) as response:
                body = response.read(5_000_001)
        except urllib.error.HTTPError as exc:
            detail = exc.read(2000).decode("utf-8", errors="replace")
            raise RuntimeError(f"Local model server returned HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(f"Could not reach the local Ollama server: {exc}") from exc

        if len(body) > 5_000_000:
            raise RuntimeError("Local model response exceeded the 5 MB safety limit.")
        try:
            data = json.loads(body)
            content = data["message"]["content"]
            if not isinstance(content, str):
                raise TypeError("content is not text")
            return content
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise RuntimeError("Local Ollama server returned an unexpected response shape.") from exc
