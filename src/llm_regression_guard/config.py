"""Application settings, loaded from environment variables (and an optional .env file)."""

from functools import lru_cache
from typing import Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Model IDs verified on the official models overview
# (platform.claude.com/docs/en/about-claude/models/overview) on 2026-12-03.
# From the 4.6 generation on, dateless IDs are pinned snapshots, so runs are reproducible.
DEFAULT_LLM_MODEL = "claude-haiku-5-5"
DEFAULT_JUDGE_MODEL = "claude-sonnet-5-5"


class Settings(BaseSettings):
    """Runtime configuration. Every field maps to the upper-case env var of the same name."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        # "LLM_MODEL=" in .env means "not set" -> fall back to the default.
        env_ignore_empty=True,
        extra="ignore",
    )

    anthropic_api_key: SecretStr | None = None
    llm_model: str = DEFAULT_LLM_MODEL
    judge_model: str = DEFAULT_JUDGE_MODEL
    llm_cache_enabled: bool = True
    slack_webhook_url: SecretStr | None = None
    warn_threshold: float = Field(default=0.03, gt=0, lt=1)
    critical_threshold: float = Field(default=0.08, gt=0, lt=1)

    @model_validator(mode="after")
    def _check_threshold_order(self) -> Self:
        if self.critical_threshold <= self.warn_threshold:
            raise ValueError(
                f"CRITICAL_THRESHOLD ({self.critical_threshold}) must be greater than "
                f"WARN_THRESHOLD ({self.warn_threshold})"
            )
        return self

    @property
    def judge_is_independent(self) -> bool:
        """True when the judge model differs from the model under test (no self-grading)."""
        return self.judge_model != self.llm_model


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings, read once."""
    return Settings()
