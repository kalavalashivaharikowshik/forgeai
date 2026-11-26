"""Ask an LLM for JSON that must match a Pydantic model, with self-repair retries."""

import json
import re
from typing import TypeVar

from pydantic import BaseModel

from forgeai.core.llm.base import LLMClient, LLMError, Message

T = TypeVar("T", bound=BaseModel)

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def extract_json(text: str) -> str:
    """Pull the JSON object out of a model reply.

    Small models often wrap JSON in ```json fences or add chatter like
    "Sure! Here is the JSON:". This keeps only the {...} part.
    """

    text = _THINK_RE.sub("", text)  # drop any "thinking" a reasoning model printed
    match = _FENCE_RE.search(text)
    if match:
        text = match.group(1)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("No JSON object found in model output")
    return text[start : end + 1]


def generate_structured(
    llm: LLMClient,
    *,
    system: str,
    user: str,
    schema: type[T],
    model: str,
    temperature: float = 0.0,
    max_retries: int = 2,
) -> T:
    """Call the LLM and return a validated `schema` object.

    If the reply is not valid, the model is shown its own error and asked
    to fix it, up to `max_retries` extra times.
    """
    json_schema = schema.model_json_schema()
    system_full = (
        f"{system}\n\n"
        "Respond ONLY with a JSON object that matches this JSON schema:\n"
        f"{json.dumps(json_schema)}"
    )
    messages = [Message("system", system_full), Message("user", user)]
    last_error = ""

    for _attempt in range(max_retries + 1):
        response = llm.chat(messages, model, temperature=temperature, json_schema=json_schema)
        try:
            return schema.model_validate_json(extract_json(response.text))
        except ValueError as exc:  # Pydantic's ValidationError is also a ValueError
            last_error = str(exc)
            messages = [
                *messages,
                Message("assistant", response.text),
                Message(
                    "user",
                    f"Your JSON was invalid:\n{last_error}\nReturn ONLY the corrected JSON object.",
                ),
            ]

    raise LLMError(
        f"Model failed to return a valid {schema.__name__} after "
        f"{max_retries + 1} attempts. Last error: {last_error}"
    )
