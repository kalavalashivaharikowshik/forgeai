"""Disk cache for LLM answers: identical requests cost zero tokens the second time."""

import hashlib
import json
from pathlib import Path
from typing import Any

from forgeai.core.llm.base import LLMClient, LLMResponse, Message


class CachedLLM(LLMClient):
    """Wraps another client. Only deterministic requests (temperature 0) are cached."""

    def __init__(self, inner: LLMClient, cache_dir: Path) -> None:
        super().__init__()
        self.inner = inner
        self._dir = cache_dir
        self._dir.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0

    def _chat(
        self,
        messages: list[Message],
        model: str,
        *,
        temperature: float,
        json_schema: dict[str, Any] | None,
    ) -> LLMResponse:
        if temperature > 0:
            # We asked for variety (e.g. several candidate prompts): never reuse answers
            return self.inner.chat(
                messages, model, temperature=temperature, json_schema=json_schema
            )

        path = self._dir / f"{self._key(messages, model, json_schema)}.json"
        if path.exists():
            self.hits += 1
            data = json.loads(path.read_text(encoding="utf-8"))
            return LLMResponse(text=data["text"], model=model)  # 0 tokens: nothing was spent

        response = self.inner.chat(
            messages, model, temperature=temperature, json_schema=json_schema
        )
        self.misses += 1
        record = {
            "model": model,
            "text": response.text,
            "prompt_tokens": response.prompt_tokens,
            "completion_tokens": response.completion_tokens,
        }
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        return response

    @staticmethod
    def _key(messages: list[Message], model: str, json_schema: dict[str, Any] | None) -> str:
        payload = {
            "model": model,
            "messages": [message.to_dict() for message in messages],
            "schema": json_schema,
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()
