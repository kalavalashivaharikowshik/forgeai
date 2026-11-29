"""Real LLM providers: Ollama (local) and Groq (hosted, OpenAI-compatible)."""

import sys
import time
from collections.abc import Callable
from typing import Any

import httpx

from forgeai.core.llm.base import LLMClient, LLMError, LLMResponse, Message
from forgeai.core.llm.models import groq_reasoning_params


class OllamaClient(LLMClient):
    """Talks to a local Ollama server (default http://localhost:11434)."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout_s: float = 300.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        super().__init__()
        self._http = httpx.Client(base_url=base_url, timeout=timeout_s, transport=transport)

    def _chat(
        self,
        messages: list[Message],
        model: str,
        *,
        temperature: float,
        json_schema: dict[str, Any] | None,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [message.to_dict() for message in messages],
            "stream": False,
            "options": {"temperature": temperature},
        }
        if json_schema is not None:
            # Ollama "structured outputs": forces the reply to follow the schema
            payload["format"] = json_schema

        try:
            response = self._http.post("/api/chat", json=payload)
        except httpx.ConnectError as exc:
            raise LLMError(
                f"Cannot reach Ollama at {self._http.base_url}. Is Ollama running?"
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama request failed: {exc}") from exc

        if response.is_error:
            raise LLMError(f"Ollama returned {response.status_code}: {response.text}")

        data = response.json()
        return LLMResponse(
            text=data["message"]["content"],
            model=model,
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=data.get("eval_count", 0),
        )


def _failed_generation(response: httpx.Response) -> str | None:
    """Groq 400s that are model mistakes our self-repair loop can fix, not fatal request errors.

    - output_parse_failed: the model wrote invalid JSON.
    - tool_use_failed: the model made a *native* tool call. We never register tools with the API;
      our agents request tools inside their JSON reply, so Groq rejects the native call.
    Returns the text to show the model during repair, or None for a real (fatal) error.
    """
    if response.status_code != 400:
        return None
    try:
        error = response.json().get("error", {})
    except ValueError:
        return None
    code = error.get("code")
    attempted = error.get("failed_generation")
    if code == "tool_use_failed":
        return (
            "(Rejected: I made a native tool call, which is not allowed here. To use a tool I "
            f"must request it inside my JSON reply, following the schema.) Attempted: {attempted}"
        )
    # Groq attaches the model's output ONLY when the output itself was the problem
    # (output_parse_failed, json_validate_failed, ...). Request errors such as a bad API key
    # never include it, so they stay fatal.
    if attempted is not None or code == "output_parse_failed":
        return str(attempted or "")
    return None


class LLMRateLimitError(LLMError):
    """The provider is out of budget. Infrastructure, not an agent mistake: stop the run."""


MAX_RATE_LIMIT_WAIT_S = 120.0  # longer waits usually mean the DAILY token limit is used up


def _print_to_stderr(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _retry_after_seconds(response: httpx.Response, attempt: int) -> float:
    try:
        return float(response.headers.get("retry-after", 2**attempt))
    except ValueError:  # an HTTP date instead of seconds: fall back to backoff
        return float(2**attempt)


class GroqClient(LLMClient):
    """Talks to Groq's hosted API, with automatic retry on rate limits (HTTP 429)."""

    BASE_URL = "https://api.groq.com/openai/v1"

    def __init__(
        self,
        api_key: str,
        *,
        timeout_s: float = 60.0,
        max_rate_limit_retries: int = 5,
        max_wait_s: float = MAX_RATE_LIMIT_WAIT_S,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        notify: Callable[[str], None] = _print_to_stderr,
    ) -> None:
        super().__init__()
        self._http = httpx.Client(
            base_url=self.BASE_URL,
            timeout=timeout_s,
            transport=transport,
            headers={"Authorization": f"Bearer {api_key}"},
        )
        self._max_rate_limit_retries = max_rate_limit_retries
        self._max_wait_s = max_wait_s
        self._sleep = sleep
        self._notify = notify

    def _chat(
        self,
        messages: list[Message],
        model: str,
        *,
        temperature: float,
        json_schema: dict[str, Any] | None,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [message.to_dict() for message in messages],
            "temperature": temperature,
        }

        payload.update(groq_reasoning_params(model))

        if json_schema is not None:
            payload["response_format"] = {"type": "json_object"}

        response = self._post_with_retry(payload)
        failed = _failed_generation(response)
        if failed is not None:
            # Hand the bad output back: generate_structured shows it to the model and asks again
            return LLMResponse(text=failed, model=model)
        data = response.json()
        usage = data.get("usage", {})
        return LLMResponse(
            text=data["choices"][0]["message"]["content"],
            model=model,
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
        )

    def _post_with_retry(self, payload: dict[str, Any]) -> httpx.Response:
        for attempt in range(self._max_rate_limit_retries + 1):
            try:
                response = self._http.post("/chat/completions", json=payload)
            except httpx.HTTPError as exc:
                raise LLMError(f"Groq request failed: {exc}") from exc

            if response.status_code == 429 and attempt < self._max_rate_limit_retries:
                wait_s = _retry_after_seconds(response, attempt)
                if wait_s > self._max_wait_s:
                    raise LLMRateLimitError(
                        f"Groq asked us to wait {wait_s:.0f}s (more than {self._max_wait_s:.0f}s), "
                        "which usually means the daily token limit is used up. Re-run later: "
                        "finished LLM calls are cached, so completed work is not paid for twice."
                    )
                self._notify(
                    f"Groq rate limit: waiting {wait_s:.0f}s "
                    f"(retry {attempt + 1} of {self._max_rate_limit_retries})..."
                )
                self._sleep(wait_s)
                continue
            if response.is_error and _failed_generation(response) is None:
                raise LLMError(f"Groq returned {response.status_code}: {response.text[:500]}")
            return response
        raise LLMRateLimitError("Groq rate limit: all retries used")
