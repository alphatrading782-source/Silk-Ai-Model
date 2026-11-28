"""Model adapters used by the SILK runtime.

The runtime deliberately depends on a tiny interface so that providers can be
changed without changing task persistence, tools, or safety policy.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol, Sequence


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str


class ModelAdapter(Protocol):
    def complete(self, messages: Sequence[ChatMessage]) -> str:
        """Return the assistant's raw text response."""


class OpenAICompatibleModel:
    """Minimal adapter for chat-completions-compatible HTTP endpoints.

    This adapter does not grant the model tools or network access. Tool
    execution remains inside the local allowlisted registry.
    """

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 60.0,
        temperature: float = 0.2,
    ) -> None:
        if not api_key.strip():
            raise ValueError("An API key is required.")
        if not model.strip():
            raise ValueError("A model name is required.")
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.temperature = temperature

    @classmethod
    def from_env(cls) -> "OpenAICompatibleModel":
        return cls(
            api_key=os.environ.get("SILK_API_KEY", ""),
            model=os.environ.get("SILK_MODEL", ""),
            base_url=os.environ.get("SILK_BASE_URL", "https://api.openai.com/v1"),
            timeout=float(os.environ.get("SILK_REQUEST_TIMEOUT", "60")),
        )

    def complete(self, messages: Sequence[ChatMessage]) -> str:
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": message.role, "content": message.content}
                for message in messages
            ],
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:1000]
            raise RuntimeError(f"Model provider returned HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Could not reach model provider: {exc.reason}") from exc
        except (TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Invalid or timed-out model response: {exc}") from exc

        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("Provider response did not contain choices[0].message.content") from exc
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("Model returned an empty response.")
        return content
