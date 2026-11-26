"""A scripted fake LLM for tests. No network, instant, predictable."""

from typing import Any

from forgeai.core.llm.base import LLMClient, LLMError, LLMResponse, Message


class FakeLLM(LLMClient):
    """Returns pre-written replies in order, and remembers every request."""

    def __init__(self, replies: list[str]) -> None:
        super().__init__()
        self._replies = list(replies)
        self.calls: list[list[Message]] = []

    def _chat(
        self,
        messages: list[Message],
        model: str,
        *,
        temperature: float,
        json_schema: dict[str, Any] | None,
    ) -> LLMResponse:
        self.calls.append(list(messages))
        if not self._replies:
            raise LLMError("FakeLLM ran out of scripted replies")
        text = self._replies.pop(0)
        return LLMResponse(
            text=text,
            model=model,
            prompt_tokens=10,
            completion_tokens=len(text.split()),
        )
