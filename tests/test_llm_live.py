"""Live tests against the real LLM provider in your .env. Skipped by default.

Run with:  pytest -m live -v -s -k structured
"""

import pytest
from pydantic import BaseModel

from forgeai.config import get_settings
from forgeai.core.llm import generate_structured, get_llm

pytestmark = pytest.mark.live

SETTINGS = get_settings()
# Every distinct model used by a role (factory and judge may be the same model)
MODELS = sorted({SETTINGS.factory_model, SETTINGS.agent_model, SETTINGS.judge_model})


class CapitalAnswer(BaseModel):
    country: str
    capital: str


@pytest.mark.parametrize("model", MODELS)
def test_model_returns_structured_output(model):
    llm = get_llm(SETTINGS)
    result = generate_structured(
        llm,
        system="You are a geography expert.",
        user="What is the capital of France?",
        schema=CapitalAnswer,
        model=model,
        max_retries=SETTINGS.llm_max_retries,
    )
    print(f"\n{model} -> {result} | tokens={llm.usage.total_tokens}")
    assert "paris" in result.capital.lower()
