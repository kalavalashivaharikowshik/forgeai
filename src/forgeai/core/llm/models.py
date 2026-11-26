"""Model-specific knowledge: model families and Groq reasoning settings."""

import re
from typing import Any

# Reasoning models "think" before answering, and thinking costs tokens.
# Keep it small so our free-tier daily budget lasts.
_GROQ_REASONING_PARAMS: list[tuple[str, dict[str, Any]]] = [
    ("openai/gpt-oss", {"reasoning_effort": "low", "include_reasoning": False}),
    ("qwen/qwen3", {"reasoning_effort": "none"}),
]


def groq_reasoning_params(model: str) -> dict[str, Any]:
    """Extra request fields for Groq reasoning models (empty dict for other models)."""
    for prefix, params in _GROQ_REASONING_PARAMS:
        if model.startswith(prefix):
            return dict(params)
    return {}


def model_family(model: str) -> str:
    """Rough model family, used to make sure the judge is not the agent's 'sibling'.

    'openai/gpt-oss-20b' -> 'openai'   'qwen/qwen3.8-27b' -> 'qwen'
    'qwen2.5:7b-instruct' -> 'qwen'    'llama3.1:8b'      -> 'llama'
    """
    if "/" in model:
        return model.split("/", 1)[0].lower()
    match = re.match(r"[a-zA-Z]+", model)
    return match.group(0).lower() if match else model.lower()
