"""Application settings, loaded from environment variables (and an optional .env file)."""

from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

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

    # --- LLM ("simulated" = offline keyword simulator, for demos without an API key)
    llm_provider: Literal["anthropic", "simulated"] = "anthropic"
    anthropic_api_key: SecretStr | None = None
    llm_model: str = DEFAULT_LLM_MODEL
    judge_model: str = DEFAULT_JUDGE_MODEL
    llm_cache_enabled: bool = True
    judge_effort: Literal["low", "medium", "high"] = "low"
    max_concurrency: int = Field(default=5, ge=1, le=50)
    max_retries: int = Field(default=4, ge=0, le=10)

    # --- Alerting
    slack_webhook_url: SecretStr | None = None
    report_base_url: str | None = None  # where reports are published, for links in alerts

    # --- Regression gates (absolute drop of the pass rate, 0.03 = 3 points)
    warn_threshold: float = Field(default=0.03, gt=0, lt=1)
    critical_threshold: float = Field(default=0.08, gt=0, lt=1)
    min_judge_score: int = Field(default=3, ge=1, le=5)  # summary must score >= this to pass
    significance_level: float = Field(default=0.05, gt=0, lt=1)
    require_significance: bool = True  # FAIL needs a large AND significant drop

    # --- Slow drift
    drift_window: int = Field(default=7, ge=2, le=100)
    drift_threshold: float = Field(default=0.03, gt=0, lt=1)

    # --- Paths
    prompts_dir: Path = Path("prompts")
    dataset_path: Path = Path("data/golden/dataset.json")
    runs_dir: Path = Path("runs")
    reports_dir: Path = Path("reports")
    cache_dir: Path = Path(".llm_cache")

    log_level: str = "INFO"

    @model_validator(mode="after")
    def _check_threshold_order(self) -> Self:
        if self.critical_threshold <= self.warn_threshold:
            raise ValueError(
                f"CRITICAL_THRESHOLD ({self.critical_threshold}) must be greater than "
                f"WARN_THRESHOLD ({self.warn_threshold})"
            )
        return self

    @model_validator(mode="after")
    def _check_webhook(self) -> Self:
        # Only ever POST run data to Slack over HTTPS, never to an arbitrary URL.
        url = self.slack_webhook_url.get_secret_value() if self.slack_webhook_url else None
        if url and not url.startswith("https://hooks.slack.com/"):
            raise ValueError("SLACK_WEBHOOK_URL must start with https://hooks.slack.com/")
        return self

    @property
    def judge_is_independent(self) -> bool:
        """True when the judge model differs from the model under test (no self-grading)."""
        return self.judge_model != self.llm_model

    @property
    def db_path(self) -> Path:
        return self.runs_dir / "history.sqlite"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings, read once."""
    return Settings()
