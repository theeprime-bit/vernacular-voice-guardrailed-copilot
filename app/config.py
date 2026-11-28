from __future__ import annotations

import os
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the Vernacular Voice Guardrailed Copilot."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = ""
    reasoning_model: str = "gemini-4-neon"
    subtask_model: str = "gemini-4-hydrogen"
    fallback_model: str = "gemma-4-26b-a4b-it"

    port: int = 8080
    log_level: str = "INFO"
    default_operator_role: str = "ops_manager"
    max_single_payment_review_inr: int = 250000
    shadow_mode_default: bool = True

    @property
    def has_live_api_key(self) -> bool:
        return bool((self.gemini_api_key or os.getenv("GEMINI_API_KEY", "")).strip())

    @property
    def effective_api_key(self) -> str:
        return (self.gemini_api_key or os.getenv("GEMINI_API_KEY", "")).strip()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
