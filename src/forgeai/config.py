"""Central configuration for ForgeAI.

All settings live here. Values can be overridden with environment
variables (prefixed with FORGEAI_) or a .env file in the project root.
Example: FORGEAI_LLM_PROVIDER=groq
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# src/forgeai/config.py -> parents[2] is the project root folder
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """All ForgeAI settings, validated by Pydantic."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_prefix="FORGEAI_",
        extra="ignore",
    )

    # --- App ---
    app_name: str = "ForgeAI"
    environment: Literal["dev", "test", "prod"] = "dev"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # --- LLM provider ---
    llm_provider: Literal["ollama", "groq"] = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    groq_api_key: SecretStr | None = None

    # --- Model roles (defaults are the local Ollama models; .env overrides for Groq) ---
    factory_model: str = "qwen2.5:7b-instruct"  # interviews, builds agents, writes tests
    agent_model: str = "qwen2.5:7b-instruct"  # runs the generated agent
    judge_model: str = "llama3.1:8b"  # grades answers; use a DIFFERENT family than agent_model

    # --- LLM behaviour ---
    llm_timeout_s: float = Field(default=300.0, gt=0)  # local CPU models can be slow
    llm_max_retries: int = Field(default=2, ge=0, le=5)  # self-repair attempts for bad JSON
    llm_cache_enabled: bool = True  # identical requests are answered from disk
    embedding_model: str = "BAAI/bge-small-en-v1.5"  # small, fast, runs on CPU

    # --- Factory rules (from the assignment) ---
    max_iterations: int = Field(default=3, ge=1, le=3)
    max_clarifying_questions: int = Field(default=5, ge=0, le=5)
    min_eval_cases: int = Field(default=20, ge=20)
    holdout_ratio: float = Field(default=0.3, gt=0.0, lt=1.0)
    judge_trust_threshold: float = Field(default=0.75, gt=0.0, le=1.0)
    run_token_budget: int | None = Field(default=None, gt=0)
    run_time_budget_s: float | None = Field(default=None, gt=0)
    optimizer_patience: int = Field(default=2, ge=1, le=3)

    # --- Paths ---
    data_dir: Path = PROJECT_ROOT / "data"
    runs_dir: Path = PROJECT_ROOT / "runs"
    prompts_dir: Path = PROJECT_ROOT / "prompts"
    cache_dir: Path = PROJECT_ROOT / ".cache"  # downloaded models, LLM cache (git-ignored)


@lru_cache
def get_settings() -> Settings:
    """Return one shared Settings object (created once, then reused)."""
    return Settings()
