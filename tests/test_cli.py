"""End-to-end CLI runs with the offline simulator (no network, no key)."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from llm_regression_guard import cli
from llm_regression_guard.config import get_settings
from llm_regression_guard.prompts import active_version

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = str(ROOT / "tests" / "fixtures" / "mini_dataset.json")


@pytest.fixture(autouse=True)
def simulated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.chdir(ROOT)
    for name, value in {
        "LLM_PROVIDER": "simulated",
        "RUNS_DIR": str(tmp_path / "runs"),
        "REPORTS_DIR": str(tmp_path / "reports"),
        "CACHE_DIR": str(tmp_path / "cache"),
        "SLACK_WEBHOOK_URL": "",
        "LOG_LEVEL": "WARNING",
    }.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


def test_prompts_lists_versions(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["prompts"]) == 0
    out = capsys.readouterr().out
    # The active prompt changes in prompt PRs, so read it instead of hard-coding it.
    assert f"* {active_version(ROOT / 'prompts')}" in out
    assert all(v in out for v in ("v1", "v2", "v3"))


def test_eval_degraded_prompt_is_flagged(capsys: pytest.CaptureFixture[str]) -> None:
    code = cli.main(["eval", "--prompt", "v3", "--baseline", "v2", "--dataset", FIXTURE])
    out = capsys.readouterr().out
    assert "[SIMULATED]" in out
    assert "STATUS" in out
    # 8 cases: a drop is never significant, so it is at most a warning (exit 0).
    assert code == 0


def test_eval_then_compare_and_history(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["eval", "--prompt", "v1", "--baseline", "none", "--dataset", FIXTURE]) == 0
    assert cli.main(["eval", "--prompt", "v2", "--baseline", "none", "--dataset", FIXTURE]) == 0
    capsys.readouterr()
    assert cli.main(["compare", "v1", "v2"]) == 0
    assert "compare v1 -> v2" in capsys.readouterr().out
    assert cli.main(["history", "--all"]) == 0
    assert capsys.readouterr().out.count("SIM") == 2


def test_compare_without_runs_is_a_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["compare", "v1", "v2"]) == cli.EXIT_USAGE
    assert "no stored run" in capsys.readouterr().err


def test_dataset_check_on_fixture(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["dataset", "check", "--path", FIXTURE]) == 0
    assert cli.main(["dataset", "check", "--path", FIXTURE, "--strict"]) == 1
