"""Live tests against the real LLM. Skipped by default.

Run with:  pytest -m live -v -s
"""

import pytest
from pydantic import BaseModel

from forgeai.config import get_settings
from forgeai.core.llm import generate_structured, get_llm

pytestmark = pytest.mark.live

SETTINGS = get_settings()


class CapitalAnswer(BaseModel):
    country: str
    capital: str


@pytest.mark.parametrize("model", [SETTINGS.generator_model, SETTINGS.judge_model])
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
    print(
        f"\n{model} -> {result} "
        f"| calls={llm.usage.calls} tokens={llm.usage.total_tokens} "
        f"time={llm.usage.total_latency_s:.1f}s"
    )
    assert "paris" in result.capital.lower()
