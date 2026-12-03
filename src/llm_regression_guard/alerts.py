"""Slack alerts through an incoming webhook, with a dry-run mode."""

import json
import logging
import urllib.error
import urllib.request
from typing import Any

from pydantic import SecretStr

from llm_regression_guard.compare import Comparison, Status
from llm_regression_guard.drift import DriftResult
from llm_regression_guard.results import RunRecord

logger = logging.getLogger(__name__)

_ICON = {
    Status.PASS: ":large_green_circle:",
    Status.WARNING: ":warning:",
    Status.FAIL: ":red_circle:",
}


def headline(comparison: Comparison) -> str:
    """One line with the key figures, e.g. "3 regressions, pass rate 94.0% -> 89.0%"."""
    c = comparison
    return (
        f"{len(c.regressions)} regression(s), {len(c.improvements)} improvement(s), "
        f"pass rate {c.baseline_pass_rate:.1%} -> {c.candidate_pass_rate:.1%} "
        f"(McNemar p = {c.p_value:.3f})"
    )


def build_payload(
    run: RunRecord,
    comparison: Comparison | None,
    drift: DriftResult | None,
    report_url: str | None,
) -> dict[str, Any]:
    m = run.metadata
    sim = " [SIMULATED]" if m.simulated else ""
    if comparison is not None:
        status = comparison.status
        title = (
            f"{_ICON[status]} {status.value.upper()}{sim}: prompt {m.prompt_version} vs "
            f"{comparison.baseline.metadata.prompt_version} on {m.model}"
        )
        body = headline(comparison)
        if comparison.reasons:
            body += "\n" + "\n".join(f"• {r}" for r in comparison.reasons)
        if comparison.regressions:
            ids = ", ".join(ch.case_id for ch in comparison.regressions[:10])
            body += f"\nRegressed cases: {ids}"
    else:
        title = f":information_source: Run{sim}: prompt {m.prompt_version} on {m.model}"
        body = f"pass rate {run.summary.pass_rate:.1%}, no baseline"
    if drift is not None and drift.alert:
        title = f":chart_with_downwards_trend: SLOW DRIFT{sim} - " + title
        body = f"{drift.reason}\n{body}"
    if report_url:
        body += f"\n<{report_url}|Open the report>"
    text = f"{title}\n{body}"
    return {
        "text": text,  # fallback for notifications
        "blocks": [
            {"type": "header", "text": {"type": "plain_text", "text": title[:150], "emoji": True}},
            {"type": "section", "text": {"type": "mrkdwn", "text": body[:2900]}},
            {
                "type": "context",
                "elements": [
                    {
                        "type": "mrkdwn",
                        "text": f"run `{m.run_id}` · dataset {m.dataset_version} · "
                        f"judge {m.judge_model or 'off'}",
                    }
                ],
            },
        ],
    }


def should_alert(comparison: Comparison | None, drift: DriftResult | None) -> bool:
    """Notify on warning/fail or slow drift; stay quiet when everything passes."""
    if drift is not None and drift.alert:
        return True
    return comparison is not None and comparison.status is not Status.PASS


def send_slack(payload: dict[str, Any], webhook: SecretStr | None, *, dry_run: bool) -> bool:
    """POST the payload. In dry-run (or without a webhook) print it instead. Never raises."""
    if dry_run or webhook is None:
        reason = "dry-run" if dry_run else "SLACK_WEBHOOK_URL not set"
        print(f"[slack {reason}] would send:\n{json.dumps(payload, indent=2, ensure_ascii=False)}")
        return False
    request = urllib.request.Request(
        webhook.get_secret_value(),
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            ok: bool = response.status == 200
    except (urllib.error.URLError, TimeoutError) as exc:
        # An alerting failure must not hide the evaluation result: log and carry on.
        logger.error("slack alert failed", extra={"error": str(exc)})
        return False
    return ok
