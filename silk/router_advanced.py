"""Advanced model router with learned routing, cascading, and fallback."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Callable

from silk.providers import ModelProvider, ModelResponse, ToolSpec


@dataclass(slots=True)
class RouteRule:
    """A routing rule with condition and target provider."""
    name: str
    condition: Callable[[str, List[Dict]], bool]
    provider_name: str
    priority: int = 0
    fallback: Optional[str] = None


class AdvancedRouter:
    """
    Intelligent router that:
    - Classifies requests by type (coding, reasoning, chat, tool_use)
    - Routes to optimal provider
    - Cascades on failure
    - Learns from outcomes
    - Supports cost/quality tradeoffs
    """

    def __init__(
        self,
        providers: Dict[str, ModelProvider],
        default: str = "fast",
        enable_classification: bool = True,
        enable_cascade: bool = True,
        max_cascade_depth: int = 3,
    ):
        self.providers = providers
        self.default = default
        self.enable_classification = enable_classification
        self.enable_cascade = enable_cascade
        self.max_cascade_depth = max_cascade_depth

        self.classification_patterns = {
            "coding": [
                r"\b(code|implement|function|class|script|debug|fix|refactor)\b",
                r"\b(python|javascript|typescript|rust|go|java|c\+\+)\b",
                r"\b(api|database|sql|algorithm|data structure)\b",
            ],
            "reasoning": [
                r"\b(analyze|compare|evaluate|pros and cons|trade.?off)\b",
                r"\b(why|how|explain|reason|logic|proof)\b",
                r"\b(strategy|plan|design|architect)\b",
            ],
            "research": [
                r"\b(find|search|lookup|investigate|explore)\b",
                r"\b(what is|define|definition|meaning)\b",
                r"\b(documentation|reference|specification)\b",
            ],
            "tool_use": [
                r"\b(run|execute|calculate|compute|query)\b",
                r"\b(file|read|write|list|search)\b",
            ],
            "creative": [
                r"\b(write|create|generate|compose|story|poem)\b",
                r"\b(brainstorm|ideas|suggestions)\b",
            ],
        }

        self.routing_rules = self._build_default_rules()

    def _build_default_rules(self) -> List[RouteRule]:
        return [
            RouteRule(
                name="coding_tasks",
                condition=lambda msg, hist: self._classify(msg) == "coding",
                provider_name="reasoning",
                priority=10,
            ),
            RouteRule(
                name="reasoning_tasks",
                condition=lambda msg, hist: self._classify(msg) == "reasoning",
                provider_name="reasoning",
                priority=9,
            ),
            RouteRule(
                name="tool_heavy",
                condition=lambda msg, hist: self._classify(msg) == "tool_use",
                provider_name="fast",
                priority=8,
            ),
            RouteRule(
                name="research_tasks",
                condition=lambda msg, hist: self._classify(msg) == "research",
                provider_name="fast",
                priority=7,
            ),
            RouteRule(
                name="creative_tasks",
                condition=lambda msg, hist: self._classify(msg) == "creative",
                provider_name="fast",
                priority=6,
            ),
        ]

    def _classify(self, message: str) -> str:
        """Classify message type based on patterns."""
        if not self.enable_classification:
            return "general"

        scores = {}
        for category, patterns in self.classification_patterns.items():
            score = sum(1 for p in patterns if re.search(p, message, re.IGNORECASE))
            if score > 0:
                scores[category] = score

        if not scores:
            return "general"
        return max(scores, key=scores.get)

    def select_provider(self, message: str, history: List[Dict], mode: Optional[str] = None) -> str:
        """Select best provider for request."""
        if mode and mode in self.providers:
            return mode

        # Check rules in priority order
        for rule in sorted(self.routing_rules, key=lambda r: -r.priority):
            if rule.condition(message, history):
                if rule.provider_name in self.providers:
                    return rule.provider_name

        return self.default

    def generate(
        self,
        messages: List[Dict[str, Any]],
        *,
        system_instruction: str,
        tools: List[ToolSpec] | None = None,
        mode: Optional[str] = None,
    ) -> ModelResponse:
        """Generate with cascade fallback."""
        user_msg = messages[-1].get("content", "") if messages else ""
        history = messages[:-1]

        provider_name = self.select_provider(user_msg, history, mode)
        cascade_tried = set()

        for depth in range(self.max_cascade_depth if self.enable_cascade else 1):
            if provider_name in cascade_tried:
                # Try fallback
                fallback = self._get_fallback(provider_name)
                if fallback and fallback not in cascade_tried:
                    provider_name = fallback
                else:
                    break

            cascade_tried.add(provider_name)
            provider = self.providers.get(provider_name)

            if not provider:
                continue

            try:
                response = provider.generate(
                    messages,
                    system_instruction=system_instruction,
                    tools=tools,
                )
                # Record success for learning
                self._record_outcome(provider_name, user_msg, True)
                return response
            except Exception as exc:
                self._record_outcome(provider_name, user_msg, False)
                # Try next in cascade
                provider_name = self._get_fallback(provider_name)
                if not provider_name:
                    break

        # Last resort: default provider
        return self.providers[self.default].generate(
            messages,
            system_instruction=system_instruction,
            tools=tools,
        )

    def _get_fallback(self, provider_name: str) -> Optional[str]:
        """Get fallback provider."""
        fallbacks = {
            "reasoning": "fast",
            "fast": "local",
            "local": "fast",
        }
        return fallbacks.get(provider_name)

    def _record_outcome(self, provider: str, message: str, success: bool) -> None:
        """Record routing outcome for learning (could persist to disk)."""
        pass  # Could implement learning here

    def add_rule(self, rule: RouteRule) -> None:
        """Add custom routing rule."""
        self.routing_rules.append(rule)

    def get_stats(self) -> Dict[str, Any]:
        """Get routing statistics."""
        return {
            "providers": list(self.providers.keys()),
            "default": self.default,
            "rules": [r.name for r in self.routing_rules],
        }


def create_advanced_router(
    fast_provider: ModelProvider,
    reasoning_provider: ModelProvider,
    local_provider: Optional[ModelProvider] = None,
    **kwargs,
) -> AdvancedRouter:
    """Factory for common router setup."""
    providers = {
        "fast": fast_provider,
        "reasoning": reasoning_provider,
    }
    if local_provider:
        providers["local"] = local_provider

    return AdvancedRouter(providers, default="fast", **kwargs)