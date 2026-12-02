"""Model provider abstractions for SILK (local Ollama and optional Gemini)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(slots=True)
class ToolSpec:
    """Normalized tool schema passed to model providers."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(slots=True)
class ToolCall:
    """Normalized tool invocation emitted by a model."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(slots=True)
class ModelResponse:
    """Normalized response from a model turn."""

    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    interaction_id: str | None = None


class ModelProvider(Protocol):
    """Protocol implemented by all SILK model backends."""

    def generate(
        self,
        messages: list[dict[str, Any]],
        *,
        system_instruction: str,
        tools: list[ToolSpec] | None = None,
    ) -> ModelResponse:
        ...


class OllamaProvider:
    """100% local open-weights model provider using Ollama's /api/chat endpoint."""

    def __init__(self, model: str, base_url: str = "http://localhost:11434", timeout: int = 180) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def generate(
        self,
        messages: list[dict[str, Any]],
        *,
        system_instruction: str,
        tools: list[ToolSpec] | None = None,
    ) -> ModelResponse:
        payload_messages = [{"role": "system", "content": system_instruction}, *messages]
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": payload_messages,
            "stream": False,
            "options": {"num_ctx": 2048},
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]

        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Cannot reach local Ollama server at {self.base_url}. "
                "Start Ollama or set SILK_PROVIDER=gemini."
            ) from exc

        msg = data.get("message", {})
        raw_calls = msg.get("tool_calls") or []
        parsed_calls: list[ToolCall] = []
        for idx, call in enumerate(raw_calls):
            fn = call.get("function", {})
            args = fn.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args) if args.strip() else {}
            parsed_calls.append(
                ToolCall(
                    id=str(call.get("id") or f"call_{idx}"),
                    name=str(fn.get("name", "")),
                    arguments=args if isinstance(args, dict) else {},
                )
            )
        return ModelResponse(text=msg.get("content", "") or "", tool_calls=parsed_calls)


class GeminiProvider:
    """Gemini provider using the official google-genai Interactions API."""

    def __init__(self, model: str = "gemini-4-hydrogen", api_key: str | None = None) -> None:
        try:
            from google import genai
        except ImportError as exc:
            raise RuntimeError(
                "google-genai is not installed. Run: pip install -e '.[gemini]'"
            ) from exc

        self.model = model
        self.client = genai.Client(api_key=api_key) if api_key else genai.Client()

    def generate(
        self,
        messages: list[dict[str, Any]],
        *,
        system_instruction: str,
        tools: list[ToolSpec] | None = None,
    ) -> ModelResponse:
        # Format conversation history into a clean prompt for stateless/turn-based calls.
        transcript_lines: list[str] = []
        for m in messages:
            role = m.get("role", "user").upper()
            content = m.get("content", "")
            transcript_lines.append(f"{role}: {content}")
        prompt = "\n\n".join(transcript_lines) if transcript_lines else ""

        kwargs: dict[str, Any] = {
            "model": self.model,
            "input": prompt,
            "system_instruction": system_instruction,
        }
        if tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                }
                for t in tools
            ]

        interaction = self.client.interactions.create(**kwargs)
        tool_calls: list[ToolCall] = []
        for step in getattr(interaction, "outputs", None) or getattr(interaction, "steps", None) or []:
            if getattr(step, "type", None) == "function_call":
                args = getattr(step, "arguments", {}) or {}
                if isinstance(args, str):
                    args = json.loads(args) if args.strip() else {}
                tool_calls.append(
                    ToolCall(
                        id=str(getattr(step, "id", f"call_{len(tool_calls)}")),
                        name=str(getattr(step, "name", "")),
                        arguments=args if isinstance(args, dict) else {},
                    )
                )

        return ModelResponse(
            text=getattr(interaction, "output_text", None) or "",
            tool_calls=tool_calls,
            interaction_id=getattr(interaction, "id", None),
        )


class SilkLocalProvider:
    """Runs your own trained SilkLM PyTorch checkpoint locally with zero external APIs.
    
    Supports both original SilkLM (silk.model) and advanced SilkLM (silk.model_advanced).
    Auto-detects which architecture from checkpoint config.
    """

    def __init__(
        self,
        checkpoint_path: str,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.95,
        repetition_penalty: float = 1.05,
    ) -> None:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch is required for silk-local. Run: pip install -e '.[train]'"
            ) from exc

        from pathlib import Path
        from silk.tokenizer import ByteTokenizer

        ckpt_file = Path(checkpoint_path)
        if not ckpt_file.is_file():
            raise FileNotFoundError(
                f"No trained SilkLM checkpoint at {ckpt_file}. Run `python -m silk train <data.txt>` first."
            )

        self._torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load checkpoint
        payload = torch.load(ckpt_file, map_location=self.device)
        config_dict = payload["config"]
        
        # Auto-detect model type from config keys
        # Advanced model has: hidden_mult, attn_type, qk_norm, parallel_block, etc.
        is_advanced = any(k in config_dict for k in ["hidden_mult", "attn_type", "qk_norm", "parallel_block", "moe"])
        
        if is_advanced:
            from silk.model_advanced import SilkLM, SilkModelConfig
        else:
            from silk.model import SilkLM, SilkModelConfig
        
        cfg = SilkModelConfig(**config_dict)
        self.model = SilkLM(cfg).to(self.device)
        self.model.load_state_dict(payload["state_dict"])
        self.model.eval()
        self.tokenizer = ByteTokenizer()
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.repetition_penalty = repetition_penalty
        
        print(f"[SilkLocalProvider] Loaded {'advanced' if is_advanced else 'standard'} SilkLM")
        print(f"  Params: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"  Config: {config_dict}")
        print(f"  Device: {self.device}")

    def generate(
        self,
        messages: list[dict[str, Any]],
        *,
        system_instruction: str,
        tools: list[ToolSpec] | None = None,
    ) -> ModelResponse:
        # Build prompt with conversation history
        prompt_parts = [f"System: {system_instruction}"]
        for m in messages[-8:]:  # Keep last 8 messages for context
            role = m.get('role', 'user').capitalize()
            content = m.get('content', '')
            prompt_parts.append(f"{role}: {content}")
        prompt_parts.append("Assistant:")
        prompt = "\n".join(prompt_parts)

        # Encode and generate
        ids = self.tokenizer.encode(prompt, add_bos=True)
        idx = self._torch.tensor([ids], dtype=self._torch.long, device=self.device)
        
        # Use advanced generation if available
        if hasattr(self.model, 'generate_tokens'):
            # Check signature for advanced parameters
            import inspect
            sig = inspect.signature(self.model.generate_tokens)
            kwargs = {"max_new_tokens": self.max_new_tokens}
            if 'temperature' in sig.parameters:
                kwargs['temperature'] = self.temperature
            if 'top_k' in sig.parameters:
                kwargs['top_k'] = self.top_k
            if 'top_p' in sig.parameters:
                kwargs['top_p'] = self.top_p
            if 'repetition_penalty' in sig.parameters:
                kwargs['repetition_penalty'] = self.repetition_penalty
            
            out_ids = self.model.generate_tokens(idx, **kwargs)[0].tolist()
        else:
            out_ids = self.model.generate_tokens(idx, max_new_tokens=self.max_new_tokens)[0].tolist()
        
        generated = self.tokenizer.decode(out_ids[len(ids):])
        return ModelResponse(text=generated.strip())


class RouterProvider:
    """Routes requests between a fast model and a deep-reasoning model."""

    def __init__(self, fast: ModelProvider, reasoning: ModelProvider | None = None) -> None:
        self.fast = fast
        self.reasoning = reasoning or fast

    def generate(
        self,
        messages: list[dict[str, Any]],
        *,
        system_instruction: str,
        tools: list[ToolSpec] | None = None,
        mode: str = "fast",
    ) -> ModelResponse:
        target = self.reasoning if mode == "reasoning" else self.fast
        return target.generate(messages, system_instruction=system_instruction, tools=tools)

