"""LLM access for ForgeAI.

Usage:
    from forgeai.core.llm import get_llm, generate_structured
    llm = get_llm()
"""

from forgeai.config import Settings, get_settings
from forgeai.core.llm.base import LLMClient, LLMError, LLMResponse, Message, UsageTracker
from forgeai.core.llm.fake import FakeLLM
from forgeai.core.llm.providers import GroqClient, OllamaClient
from forgeai.core.llm.structured import extract_json, generate_structured


def get_llm(settings: Settings | None = None) -> LLMClient:
    """Create the LLM client chosen by FORGEAI_LLM_PROVIDER."""
    settings = settings or get_settings()
    if settings.llm_provider == "ollama":
        return OllamaClient(settings.ollama_base_url, timeout_s=settings.llm_timeout_s)
    if settings.groq_api_key is None:
        raise LLMError("FORGEAI_GROQ_API_KEY is required when FORGEAI_LLM_PROVIDER=groq")
    return GroqClient(settings.groq_api_key.get_secret_value(), timeout_s=settings.llm_timeout_s)


__all__ = [
    "FakeLLM",
    "GroqClient",
    "LLMClient",
    "LLMError",
    "LLMResponse",
    "Message",
    "OllamaClient",
    "UsageTracker",
    "extract_json",
    "generate_structured",
    "get_llm",
]
