"""Tests for the configuration module."""

import pytest
from pydantic import ValidationError

from forgeai import __version__
from forgeai.config import Settings, get_settings


def test_version_is_set():
    assert __version__ == "0.1.0"


def test_default_values():
    settings = Settings(_env_file=None)  # ignore any .env file, test pure defaults
    assert settings.llm_provider == "ollama"
    assert settings.max_iterations == 3
    assert settings.max_clarifying_questions == 5
    assert settings.holdout_ratio == 0.3


def test_environment_variable_overrides_default(monkeypatch):
    monkeypatch.setenv("FORGEAI_LLM_PROVIDER", "groq")
    settings = Settings(_env_file=None)
    assert settings.llm_provider == "groq"


def test_rejects_more_than_three_iterations(monkeypatch):
    monkeypatch.setenv("FORGEAI_MAX_ITERATIONS", "5")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_rejects_unknown_llm_provider(monkeypatch):
    monkeypatch.setenv("FORGEAI_LLM_PROVIDER", "openai")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_get_settings_returns_same_object():
    assert get_settings() is get_settings()
