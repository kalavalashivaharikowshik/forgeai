"""Live check of every model role (factory, agent, judge).

Usage:
    python -m forgeai.core.llm
"""

import sys
import time
from typing import Literal

from pydantic import BaseModel

from forgeai.config import get_settings
from forgeai.core.llm import LLMError, generate_structured, get_llm, model_family


class Probe(BaseModel):
    answer: str
    confidence: Literal["low", "medium", "high"]


def main() -> int:
    settings = get_settings()
    llm = get_llm(settings)
    roles = {
        "factory": settings.factory_model,
        "agent": settings.agent_model,
        "judge": settings.judge_model,
    }
    cache = "on" if settings.llm_cache_enabled else "off"
    print(f"Provider: {settings.llm_provider} | cache: {cache}\n")

    failures = 0
    for role, model in roles.items():
        tokens_before = llm.usage.total_tokens
        start = time.perf_counter()
        try:
            result = generate_structured(
                llm,
                system="You are a precise assistant.",
                user="Which is larger: 1500 * 3 or 4000? Answer in one short sentence.",
                schema=Probe,
                model=model,
                max_retries=settings.llm_max_retries,
            )
            status = f"OK  answer={result.answer!r}"
        except LLMError as exc:
            failures += 1
            status = f"FAILED  {exc}"
        tokens = llm.usage.total_tokens - tokens_before
        seconds = time.perf_counter() - start
        print(f"{role:<8} {model:<24} {status} | tokens={tokens} time={seconds:.1f}s")

    judge_family = model_family(settings.judge_model)
    agent_family = model_family(settings.agent_model)
    if judge_family == agent_family:
        print(
            f"\nWARNING: judge and agent are both '{judge_family}' models (self-preference risk)."
        )
    else:
        print(f"\nJudge family '{judge_family}' differs from agent family '{agent_family}'. Good.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
