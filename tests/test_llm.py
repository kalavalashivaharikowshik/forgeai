"""Unit tests for the LLM layer. No real LLM or internet needed."""

import json

import httpx
import pytest
from pydantic import BaseModel

from forgeai.config import Settings
from forgeai.core.llm import (
    FakeLLM,
    GroqClient,
    LLMError,
    Message,
    OllamaClient,
    extract_json,
    generate_structured,
    get_llm,
)
from forgeai.core.llm.providers import LLMRateLimitError, _failed_generation


class CityInfo(BaseModel):
    city: str
    population: int


VALID_JSON = '{"city": "Chennai", "population": 7000000}'


# ---------- extract_json ----------
def test_extract_json_plain():
    assert extract_json(VALID_JSON) == VALID_JSON


def test_extract_json_from_code_fence():
    text = f"Sure! Here it is:\n```json\n{VALID_JSON}\n```\nHope this helps."
    assert extract_json(text) == VALID_JSON


def test_extract_json_ignores_chatter():
    assert extract_json(f"Answer: {VALID_JSON} -- done") == VALID_JSON


def test_extract_json_raises_when_missing():
    with pytest.raises(ValueError):
        extract_json("I don't know.")


# ---------- generate_structured ----------
def test_generate_structured_success_first_try():
    llm = FakeLLM([VALID_JSON])
    result = generate_structured(llm, system="sys", user="q", schema=CityInfo, model="m")
    assert result == CityInfo(city="Chennai", population=7000000)
    assert len(llm.calls) == 1


def test_generate_structured_repairs_bad_output():
    llm = FakeLLM(['{"city": "Chennai", "population": "lots"}', VALID_JSON])
    result = generate_structured(llm, system="sys", user="q", schema=CityInfo, model="m")
    assert result.population == 7000000
    assert len(llm.calls) == 2
    # The second request must show the model its own error
    assert "invalid" in llm.calls[1][-1].content


def test_generate_structured_gives_up_after_retries():
    llm = FakeLLM(["nope", "still nope", "never"])
    with pytest.raises(LLMError, match="CityInfo"):
        generate_structured(llm, system="sys", user="q", schema=CityInfo, model="m", max_retries=2)
    assert len(llm.calls) == 3


def test_usage_tracker_counts_calls_and_tokens():
    llm = FakeLLM(["one two three", "four"])
    llm.chat([Message("user", "hi")], "m")
    llm.chat([Message("user", "hi")], "m")
    assert llm.usage.calls == 2
    assert llm.usage.prompt_tokens == 20
    assert llm.usage.completion_tokens == 4
    assert llm.usage.total_tokens == 24


# ---------- OllamaClient (fake HTTP server) ----------
def test_ollama_client_sends_schema_and_parses_reply():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        body = json.loads(request.content)
        assert body["stream"] is False
        assert body["format"] == {"type": "object"}
        return httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": '{"ok": true}'},
                "prompt_eval_count": 12,
                "eval_count": 5,
            },
        )

    llm = OllamaClient("http://test", transport=httpx.MockTransport(handler))
    response = llm.chat([Message("user", "hi")], "qwen", json_schema={"type": "object"})
    assert response.text == '{"ok": true}'
    assert response.prompt_tokens == 12
    assert response.completion_tokens == 5


def test_ollama_missing_model_gives_clear_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model 'nope' not found"})

    llm = OllamaClient("http://test", transport=httpx.MockTransport(handler))
    with pytest.raises(LLMError, match="not found"):
        llm.chat([Message("user", "hi")], "nope")


def test_ollama_unreachable_gives_clear_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    llm = OllamaClient("http://test", transport=httpx.MockTransport(handler))
    with pytest.raises(LLMError, match="Is Ollama running"):
        llm.chat([Message("user", "hi")], "qwen")


# ---------- GroqClient (fake HTTP server) ----------
def test_groq_retries_after_rate_limit():
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(429, headers={"retry-after": "0"})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "hello"}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1},
            },
        )

    llm = GroqClient("fake-key", transport=httpx.MockTransport(handler), sleep=lambda s: None)
    response = llm.chat([Message("user", "hi")], "llama")
    assert response.text == "hello"
    assert attempts["count"] == 2


# ---------- get_llm factory ----------
def test_get_llm_returns_ollama_when_cache_disabled():
    settings = Settings(_env_file=None, llm_cache_enabled=False)
    assert isinstance(get_llm(settings), OllamaClient)


def test_get_llm_groq_requires_api_key():
    with pytest.raises(LLMError, match="GROQ_API_KEY"):
        get_llm(Settings(_env_file=None, llm_provider="groq"))


def test_groq_parse_failure_is_repaired_by_the_retry_loop():
    replies = iter(
        [
            httpx.Response(
                400,
                json={
                    "error": {
                        "code": "output_parse_failed",
                        "message": "Parsing failed",
                        "failed_generation": "Need calculate 3*4=12. Use calculator.",
                    }
                },
            ),
            httpx.Response(200, json={"choices": [{"message": {"content": VALID_JSON}}]}),
        ]
    )
    llm = GroqClient("key", transport=httpx.MockTransport(lambda request: next(replies)))
    result = generate_structured(
        llm, system="s", user="u", schema=CityInfo, model="openai/gpt-oss-20b"
    )
    assert result.population == 7000000


def test_groq_tool_use_failed_is_repairable():
    # The exact error Groq returned for E-001 / E-018 in the ship_spares run.
    response = httpx.Response(
        400,
        json={
            "error": {
                "message": "Tool choice is none, but model called a tool",
                "type": "invalid_request_error",
                "code": "tool_use_failed",
                "failed_generation": '{"name": "csv_lookup", "arguments": {"part_no": "SP-1001"}}',
            }
        },
    )
    text = _failed_generation(response)
    assert text is not None
    assert "native tool call" in text
    assert "csv_lookup" in text  # the model sees what it attempted


def test_other_groq_400s_stay_fatal():
    response = httpx.Response(400, json={"error": {"code": "invalid_api_key"}})
    assert _failed_generation(response) is None


def _groq_with(responses, sleeps, messages):
    replies = iter(responses)
    return GroqClient(
        "test-key",
        transport=httpx.MockTransport(lambda request: next(replies)),
        sleep=sleeps.append,
        notify=messages.append,
    )


OK_REPLY = {"choices": [{"message": {"content": "hi"}}], "usage": {}}


def test_groq_announces_short_rate_limit_waits():
    sleeps, messages = [], []
    client = _groq_with(
        [httpx.Response(429, headers={"retry-after": "3"}), httpx.Response(200, json=OK_REPLY)],
        sleeps,
        messages,
    )
    reply = client.chat([Message("user", "hello")], "openai/gpt-oss-20b", temperature=0.0)
    assert reply.text == "hi"
    assert sleeps == [3.0]
    assert "waiting 3s" in messages[0]


def test_groq_stops_at_once_on_a_long_wait():
    sleeps, messages = [], []
    client = _groq_with([httpx.Response(429, headers={"retry-after": "1800"})], sleeps, messages)
    with pytest.raises(LLMError, match="daily token limit"):
        client.chat([Message("user", "hello")], "openai/gpt-oss-20b", temperature=0.0)
    assert sleeps == []  # it never sat silently waiting


def test_long_wait_raises_the_special_rate_limit_error():
    client = _groq_with([httpx.Response(429, headers={"retry-after": "1800"})], [], [])
    with pytest.raises(LLMRateLimitError):
        client.chat([Message("user", "hello")], "openai/gpt-oss-20b", temperature=0.0)


def test_groq_json_validate_failed_is_repairable():
    # The error that turned E-001 into an agent error in the human-baseline run.
    response = httpx.Response(
        400,
        json={
            "error": {
                "message": "Failed to validate JSON. Please adjust your prompt.",
                "type": "invalid_request_error",
                "code": "json_validate_failed",
                "failed_generation": '{"answer": "SP-1001 costs 3981.42"',
            }
        },
    )
    assert _failed_generation(response) == '{"answer": "SP-1001 costs 3981.42"'
