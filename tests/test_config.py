"""Tests for environment-based settings."""

import pytest
from pydantic import ValidationError

from llm_regression_guard.config import DEFAULT_JUDGE_MODEL, DEFAULT_LLM_MODEL, Settings

ENV_VARS = (
    "ANTHROPIC_API_KEY",
    "LLM_MODEL",
    "JUDGE_MODEL",
    "LLM_CACHE_ENABLED",
    "SLACK_WEBHOOK_URL",
    "WARN_THRESHOLD",
    "CRITICAL_THRESHOLD",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate each test from the developer's real environment."""
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def make_settings() -> Settings:
    # _env_file=None: never read a local .env during tests.
    return Settings(_env_file=None)


def test_defaults() -> None:
    s = make_settings()
    assert s.llm_model == DEFAULT_LLM_MODEL
    assert s.judge_model == DEFAULT_JUDGE_MODEL
    assert s.anthropic_api_key is None
    assert s.llm_cache_enabled is True
    assert (s.warn_threshold, s.critical_threshold) == (0.03, 0.08)
    assert s.judge_is_independent


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "model-a")
    monkeypatch.setenv("JUDGE_MODEL", "model-a")
    monkeypatch.setenv("LLM_CACHE_ENABLED", "false")
    monkeypatch.setenv("WARN_THRESHOLD", "0.05")
    monkeypatch.setenv("CRITICAL_THRESHOLD", "0.10")
    s = make_settings()
    assert s.llm_model == "model-a"
    assert s.llm_cache_enabled is False
    assert (s.warn_threshold, s.critical_threshold) == (0.05, 0.10)
    assert not s.judge_is_independent


def test_empty_env_value_falls_back_to_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "")
    assert make_settings().llm_model == DEFAULT_LLM_MODEL


def test_api_key_is_never_printed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret-value")
    s = make_settings()
    assert "sk-secret-value" not in repr(s)
    assert s.anthropic_api_key is not None
    assert s.anthropic_api_key.get_secret_value() == "sk-secret-value"


@pytest.mark.parametrize(
    ("warn", "critical"),
    [("0.08", "0.03"), ("0.05", "0.05"), ("0", "0.08"), ("0.03", "1.5")],
)
def test_invalid_thresholds_are_rejected(
    monkeypatch: pytest.MonkeyPatch, warn: str, critical: str
) -> None:
    monkeypatch.setenv("WARN_THRESHOLD", warn)
    monkeypatch.setenv("CRITICAL_THRESHOLD", critical)
    with pytest.raises(ValidationError):
        make_settings()


def test_slack_webhook_must_be_a_slack_https_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SLACK_WEBHOOK_URL", "http://evil.example.com/hook")
    with pytest.raises(ValidationError):
        make_settings()
    monkeypatch.setenv("SLACK_WEBHOOK_URL", "https://hooks.slack.com/services/T/B/x")
    assert make_settings().slack_webhook_url is not None
