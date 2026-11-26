"""Tests for the response cache and the model helpers. No real LLM needed."""

import json
from pathlib import Path

import httpx
import pytest
from pydantic import BaseModel

from forgeai.config import Settings
from forgeai.core.llm import (
    CachedLLM,
    FakeLLM,
    GroqClient,
    Message,
    OllamaClient,
    extract_json,
    generate_structured,
    get_llm,
    model_family,
)

HELLO = [Message("user", "hello")]


class CityInfo(BaseModel):
    city: str
    population: int


# ---------- CachedLLM ----------
def test_identical_request_is_served_from_cache(tmp_path: Path):
    inner = FakeLLM(["first answer"])
    llm = CachedLLM(inner, tmp_path)
    assert llm.chat(HELLO, "m").text == "first answer"
    assert llm.chat(HELLO, "m").text == "first answer"
    assert len(inner.calls) == 1
    assert (llm.hits, llm.misses) == (1, 1)


def test_different_requests_are_not_mixed_up(tmp_path: Path):
    llm = CachedLLM(FakeLLM(["a", "b", "c"]), tmp_path)
    assert llm.chat([Message("user", "q1")], "m").text == "a"
    assert llm.chat([Message("user", "q2")], "m").text == "b"
    # Same question, different model -> must NOT reuse model "m"'s answer
    assert llm.chat([Message("user", "q1")], "other-model").text == "c"
    assert llm.misses == 3
    assert llm.hits == 0


def test_requests_with_temperature_are_never_cached(tmp_path: Path):
    llm = CachedLLM(FakeLLM(["a", "b"]), tmp_path)
    assert llm.chat(HELLO, "m", temperature=0.7).text == "a"
    assert llm.chat(HELLO, "m", temperature=0.7).text == "b"
    assert list(tmp_path.iterdir()) == []


def test_cache_survives_a_restart(tmp_path: Path):
    CachedLLM(FakeLLM(["saved"]), tmp_path).chat(HELLO, "m")
    fresh = CachedLLM(FakeLLM([]), tmp_path)  # would raise if it called the LLM
    assert fresh.chat(HELLO, "m").text == "saved"


def test_cache_hits_cost_zero_tokens(tmp_path: Path):
    llm = CachedLLM(FakeLLM(["one two three"]), tmp_path)
    llm.chat(HELLO, "m")
    tokens_after_first_call = llm.usage.total_tokens
    llm.chat(HELLO, "m")
    assert tokens_after_first_call > 0
    assert llm.usage.total_tokens == tokens_after_first_call


def test_structured_generation_with_repair_is_fully_cached(tmp_path: Path):
    good = '{"city": "Chennai", "population": 7000000}'
    first = CachedLLM(FakeLLM(['{"city": "Chennai", "population": "lots"}', good]), tmp_path)
    result = generate_structured(first, system="s", user="u", schema=CityInfo, model="m")
    replay = CachedLLM(FakeLLM([]), tmp_path)
    assert generate_structured(replay, system="s", user="u", schema=CityInfo, model="m") == result


def test_cache_files_are_readable_json(tmp_path: Path):
    CachedLLM(FakeLLM(["hi"]), tmp_path).chat(HELLO, "m")
    record = json.loads(next(tmp_path.iterdir()).read_text(encoding="utf-8"))
    assert record["text"] == "hi"
    assert record["model"] == "m"


# ---------- extract_json with reasoning models ----------
def test_extract_json_ignores_think_blocks():
    text = '<think>maybe {"x": 1}?</think>{"city": "Chennai", "population": 1}'
    assert extract_json(text) == '{"city": "Chennai", "population": 1}'


# ---------- Groq reasoning settings ----------
@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("openai/gpt-oss-20b", {"reasoning_effort": "low", "include_reasoning": False}),
        ("qwen/qwen3.8-27b", {"reasoning_effort": "none"}),
        ("allam-2-7b", {}),
    ],
)
def test_groq_sends_reasoning_settings_per_model(model, expected):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    GroqClient("key", transport=httpx.MockTransport(handler)).chat(HELLO, model)
    for key in ("reasoning_effort", "include_reasoning"):
        assert seen.get(key) == expected.get(key)


# ---------- model families ----------
@pytest.mark.parametrize(
    ("model", "family"),
    [
        ("openai/gpt-oss-20b", "openai"),
        ("qwen/qwen3.8-27b", "qwen"),
        ("qwen2.5:7b-instruct", "qwen"),
        ("llama3.1:8b", "llama"),
    ],
)
def test_model_family(model, family):
    assert model_family(model) == family


# ---------- factory ----------
def test_get_llm_wraps_provider_in_cache_by_default(tmp_path: Path):
    llm = get_llm(Settings(_env_file=None, cache_dir=tmp_path))
    assert isinstance(llm, CachedLLM)
    assert isinstance(llm.inner, OllamaClient)
