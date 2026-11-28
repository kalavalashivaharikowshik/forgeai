"""Tiny Groq budget check: one 'Say OK' per model (about 100 tokens in total)."""

import httpx

from forgeai.config import get_settings
from forgeai.core.llm.models import groq_reasoning_params

settings = get_settings()
key = settings.groq_api_key.get_secret_value()  # read from .env, never printed

for role, model in [
    ("factory", settings.factory_model),
    ("agent", settings.agent_model),
    ("judge", settings.judge_model),
]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with OK. " + "context " * 1500}],
        "max_tokens": 50,
        **groq_reasoning_params(model),
    }
    response = httpx.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json=payload,
        timeout=30,
    )
    if response.status_code == 200:
        print(f"{role:8} {model:28} OK: a realistic call (about 1.5K tokens) fits")
    else:
        print(f"{role:8} {model:28} {response.status_code}: {response.text[:300]}")
