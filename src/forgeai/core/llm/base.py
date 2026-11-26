"""Shared types and the abstract contract every LLM provider must follow."""

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import Any, Literal

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True)
class Message:
    """One chat message."""

    role: Role
    content: str

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True)
class LLMResponse:
    """What every provider returns, in the same shape."""

    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0


@dataclass
class UsageTracker:
    """Counts calls, tokens and time. Used later for budget enforcement."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_latency_s: float = 0.0

    def record(self, response: LLMResponse) -> None:
        self.calls += 1
        self.prompt_tokens += response.prompt_tokens
        self.completion_tokens += response.completion_tokens
        self.total_latency_s += response.latency_s

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class LLMError(RuntimeError):
    """Raised when an LLM call fails (unreachable, bad model, invalid output...)."""


class LLMClient(ABC):
    """Base class for all providers. Subclasses only implement `_chat`."""

    def __init__(self) -> None:
        self.usage = UsageTracker()

    def chat(
        self,
        messages: list[Message],
        model: str,
        *,
        temperature: float = 0.0,
        json_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Send messages to the model. Measures time and records usage automatically."""
        start = time.perf_counter()
        response = self._chat(messages, model, temperature=temperature, json_schema=json_schema)
        response = replace(response, latency_s=time.perf_counter() - start)
        self.usage.record(response)
        return response

    @abstractmethod
    def _chat(
        self,
        messages: list[Message],
        model: str,
        *,
        temperature: float,
        json_schema: dict[str, Any] | None,
    ) -> LLMResponse:
        """Provider-specific call. Must return an LLMResponse."""
