"""Runtime configuration loaded from environment variables (12-factor style)."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMSettings(BaseSettings):
    """Connection settings for the LLM backend.

    The default provider is the offline ``deterministic`` client so the whole
    system runs without network access or API keys.
    """

    model_config = SettingsConfigDict(env_prefix="LLM_", env_file=".env", extra="ignore")

    provider: Literal["deterministic", "openai_compatible"] = "deterministic"
    base_url: str = "https://api.openai.com/v1"
    api_key: SecretStr = SecretStr("")
    timeout_s: float = Field(default=30.0, gt=0)
    model_small_local: str = "llama3.1:8b"
    model_mid_tier: str = "gpt-4o-mini"
    model_frontier: str = "gpt-4o"


class OrchestratorSettings(BaseSettings):
    """Behavioural knobs for the orchestration pipeline."""

    model_config = SettingsConfigDict(env_prefix="ORCH_", env_file=".env", extra="ignore")

    retrieval_top_k: int = Field(default=4, ge=1, le=50)
    latency_weight_usd_per_s: float = Field(default=0.02, ge=0)
    max_extraction_retries: int = Field(default=2, ge=0, le=5)
    planner_max_nodes: int = Field(default=20_000, ge=100)


@lru_cache(maxsize=1)
def get_llm_settings() -> LLMSettings:
    """Return cached LLM settings."""
    return LLMSettings()


@lru_cache(maxsize=1)
def get_orchestrator_settings() -> OrchestratorSettings:
    """Return cached orchestrator settings."""
    return OrchestratorSettings()
