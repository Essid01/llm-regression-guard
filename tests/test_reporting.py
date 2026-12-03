"""Slow drift, Slack payloads and report rendering, on synthetic data."""

import json
from typing import Any

import pytest
from pydantic import SecretStr

from llm_regression_guard import alerts
from llm_regression_guard.alerts import build_payload, send_slack, should_alert
from llm_regression_guard.compare import Status, Thresholds, compare_runs
from llm_regression_guard.drift import RunPoint, detect_drift, rolling_means
from llm_regression_guard.report import TrendPoint, render_html, render_markdown
from tests.helpers import make_run

T = Thresholds()


def points(rates: list[float], statuses: list[str | None] | None = None) -> list[RunPoint]:
    statuses = statuses or [None] * len(rates)
    return [RunPoint(f"r{i}", r, s) for i, (r, s) in enumerate(zip(rates, statuses, strict=True))]


def test_rolling_means() -> None:
    assert rolling_means([1.0, 0.0, 1.0, 0.0], 2) == [None, 0.5, 0.5, 0.5]


def test_slow_decline_triggers_drift_without_any_run_alert() -> None:
    # One point lost per run: each step (-1 pt) is far below the 3-pt warning threshold.
    rates = [0.95 - 0.01 * i for i in range(14)]
    result = detect_drift(points(rates), window=7, threshold=0.03)
    assert result.alert
    assert result.drop == pytest.approx(0.07)
    assert "slow drift" in result.reason


def test_stable_series_does_not_drift() -> None:
    rates = [0.90, 0.91, 0.89, 0.90] * 4
    assert not detect_drift(points(rates), window=7, threshold=0.03).alert


def test_drop_already_reported_by_a_run_is_not_a_slow_drift() -> None:
    rates = [0.95] * 7 + [0.85] * 7
    statuses: list[str | None] = [None] * 7 + ["fail"] + [None] * 6
    result = detect_drift(points(rates, statuses), window=7, threshold=0.03)
    assert not result.alert
    assert "already reported" in result.reason


def test_not_enough_history() -> None:
    result = detect_drift(points([0.9] * 7), window=7, threshold=0.03)
    assert not result.alert and result.rolling_mean is None


def _failing_comparison() -> Any:
    base = make_run([True] * 40)
    cand = make_run([False] * 8 + [True] * 32, prompt="v3")
    return compare_runs(base, cand, T)


def test_slack_payload_has_key_figures_and_link() -> None:
    comparison = _failing_comparison()
    assert comparison.status is Status.FAIL
    payload = build_payload(comparison.candidate, comparison, None, "https://x/report.html")
    text = payload["text"]
    assert "FAIL" in text and "8 regression(s)" in text
    assert "100.0% -> 80.0%" in text
    assert "https://x/report.html" in text
    assert payload["blocks"][0]["type"] == "header"


def test_should_alert_only_on_problems() -> None:
    ok = compare_runs(make_run([True] * 10), make_run([True] * 10), T)
    assert not should_alert(ok, None)
    assert should_alert(_failing_comparison(), None)
    drift = detect_drift(points([0.95 - 0.01 * i for i in range(14)]), 7, 0.03)
    assert should_alert(ok, drift)


def test_dry_run_prints_and_sends_nothing(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("network must not be used in dry-run")

    monkeypatch.setattr(alerts.urllib.request, "urlopen", boom)
    sent = send_slack({"text": "hi"}, SecretStr("https://hooks.slack.com/x"), dry_run=True)
    assert sent is False
    assert '"text": "hi"' in capsys.readouterr().out


def test_send_posts_json(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class Response:
        status = 200

        def __enter__(self) -> "Response":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def fake_urlopen(request: Any, timeout: float) -> Response:
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data)
        return Response()

    monkeypatch.setattr(alerts.urllib.request, "urlopen", fake_urlopen)
    assert send_slack({"text": "hi"}, SecretStr("https://hooks.slack.com/x"), dry_run=False)
    assert captured == {"url": "https://hooks.slack.com/x", "body": {"text": "hi"}}


def test_network_failure_is_swallowed(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: Any, **kwargs: Any) -> None:
        raise alerts.urllib.error.URLError("down")

    monkeypatch.setattr(alerts.urllib.request, "urlopen", fail)
    assert (
        send_slack({"text": "hi"}, SecretStr("https://hooks.slack.com/x"), dry_run=False) is False
    )


def test_html_report_escapes_untrusted_text() -> None:
    comparison = _failing_comparison()
    comparison.candidate.results[0].summary = "<script>alert('x')</script>"
    trend = [
        TrendPoint("a", "d v1", 1.0, 1.0, None, None),
        TrendPoint("b", "d v3", 0.8, 0.8, 0.9, "fail"),
    ]
    html = render_html(comparison.candidate, comparison, trend, None, 7)
    assert "<script>alert(" not in html
    assert "&lt;script&gt;" in html
    assert "FAIL" in html and "case-000" in html
    assert "chart.js" in html  # trend chart included when there is history


def test_markdown_summary() -> None:
    comparison = _failing_comparison()
    md = render_markdown(comparison.candidate, comparison, None, "https://x/r.html")
    assert md.startswith("<!-- llm-regression-guard -->")
    assert "**FAIL**" in md
    assert "| pass rate | 100.0% | 80.0% | -20.0% |" in md
    assert "`case-000`" in md
    assert "[Full report](https://x/r.html)" in md
