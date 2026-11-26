"""LLM access for ForgeAI.

Usage:
    from forgeai.core.llm import get_llm, generate_structured
    llm = get_llm()
"""

from forgeai.config import Settings, get_settings
from forgeai.core.llm.base import LLMClient, LLMError, LLMResponse, Message, UsageTracker
from forgeai.core.llm.cache import CachedLLM
from forgeai.core.llm.fake import FakeLLM
from forgeai.core.llm.models import groq_reasoning_params, model_family
from forgeai.core.llm.providers import GroqClient, OllamaClient
from forgeai.core.llm.structured import extract_json, generate_structured


def _make_provider(settings: Settings) -> LLMClient:
    if settings.llm_provider == "ollama":
        return OllamaClient(settings.ollama_base_url, timeout_s=settings.llm_timeout_s)
    if settings.groq_api_key is None:
        raise LLMError("FORGEAI_GROQ_API_KEY is required when FORGEAI_LLM_PROVIDER=groq")
    return GroqClient(settings.groq_api_key.get_secret_value(), timeout_s=settings.llm_timeout_s)


def get_llm(settings: Settings | None = None) -> LLMClient:
    """Create the LLM client chosen in settings, wrapped in the disk cache if enabled."""
    settings = settings or get_settings()
    client = _make_provider(settings)
    if settings.llm_cache_enabled:
        return CachedLLM(client, settings.cache_dir / "llm")
    return client


__all__ = [
    "CachedLLM",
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
    "groq_reasoning_params",
    "model_family",
]
