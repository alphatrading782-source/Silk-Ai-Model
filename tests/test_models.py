import json

import pytest

from silk.models import ChatMessage, OllamaLocalAdapter


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, limit):
        return self.payload


class FakeOpener:
    def __init__(self, captured):
        self.captured = captured

    def open(self, request, timeout):
        self.captured["url"] = request.full_url
        self.captured["timeout"] = timeout
        self.captured["payload"] = json.loads(request.data.decode("utf-8"))
        return FakeResponse(b'{"message":{"content":"local answer"}}')


def test_ollama_adapter_sends_chat_to_local_api(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        "silk.models.urllib.request.build_opener",
        lambda *handlers: FakeOpener(captured),
    )
    adapter = OllamaLocalAdapter(model="test-model", timeout=15)
    answer = adapter.complete([ChatMessage(role="user", content="hello")])

    assert answer == "local answer"
    assert captured["url"] == "http://127.0.0.1:11434/api/chat"
    assert captured["timeout"] == 15
    assert captured["payload"]["model"] == "test-model"
    assert captured["payload"]["stream"] is False


@pytest.mark.parametrize(
    "url",
    [
        "https://api.example.com",
        "http://192.168.1.10:11434",
        "http://localhost.attacker.example:11434",
        "http://user:pass@localhost:11434",
        "http://localhost:11434/proxy",
    ],
)
def test_ollama_adapter_rejects_nonlocal_or_ambiguous_urls(url):
    with pytest.raises(ValueError, match="loopback"):
        OllamaLocalAdapter(model="test-model", base_url=url)


def test_ollama_adapter_requires_model_name():
    with pytest.raises(ValueError, match="model"):
        OllamaLocalAdapter(model=" ")
