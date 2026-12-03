"""Static HTML report (Jinja2 + Chart.js) and a Markdown summary for PR comments."""

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from jinja2 import Environment, PackageLoader, select_autoescape

from llm_regression_guard.alerts import headline
from llm_regression_guard.compare import Comparison, Status
from llm_regression_guard.drift import DriftResult, RunPoint, rolling_means
from llm_regression_guard.results import RunRecord

_ENV = Environment(
    loader=PackageLoader("llm_regression_guard", "templates"),
    autoescape=select_autoescape(["html", "j2"]),  # e-mails and model outputs are untrusted
    trim_blocks=True,
    lstrip_blocks=True,
)
_STATUS_ICON = {Status.PASS: "✅", Status.WARNING: "⚠️", Status.FAIL: "❌"}


@dataclass(frozen=True)
class TrendPoint:
    run_id: str
    label: str
    pass_rate: float
    accuracy: float
    rolling: float | None
    status: str | None


def trend_points(rows: list[sqlite3.Row], window: int) -> list[TrendPoint]:
    """History rows (oldest first) -> chart points with the rolling mean."""
    rates = [float(r["pass_rate"]) for r in rows]
    means = rolling_means(rates, window)
    return [
        TrendPoint(
            run_id=r["run_id"],
            label=f"{r['created_at'][:10]} {r['prompt_version']}",
            pass_rate=float(r["pass_rate"]),
            accuracy=float(r["accuracy"]),
            rolling=m,
            status=r["status"],
        )
        for r, m in zip(rows, means, strict=True)
    ]


def drift_points(rows: list[sqlite3.Row]) -> list[RunPoint]:
    return [RunPoint(r["run_id"], float(r["pass_rate"]), r["status"]) for r in rows]


def render_html(
    run: RunRecord,
    comparison: Comparison | None,
    trend: list[TrendPoint],
    drift: DriftResult | None,
    window: int,
) -> str:
    chart = {
        "labels": [p.label for p in trend],
        "pass_rate": [round(p.pass_rate * 100, 1) for p in trend],
        "rolling": [None if p.rolling is None else round(p.rolling * 100, 1) for p in trend],
    }
    return _ENV.get_template("report.html.j2").render(
        run=run,
        cmp=comparison,
        trend=trend,
        drift=drift,
        window=window,
        chart_json=json.dumps(chart),
        status_icon=_STATUS_ICON,
    )


def write_report(html: str, reports_dir: Path, run_id: str) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / f"{run_id}.html"
    path.write_text(html, encoding="utf-8")
    (reports_dir / "latest.html").write_text(html, encoding="utf-8")
    return path


def render_markdown(
    run: RunRecord,
    comparison: Comparison | None,
    drift: DriftResult | None,
    report_url: str | None = None,
    max_rows: int = 15,
) -> str:
    """Compact summary for a PR comment or the GitHub job summary."""
    m, s = run.metadata, run.summary
    lines = ["<!-- llm-regression-guard -->"]
    if comparison is None:
        lines.append(f"## LLM eval: prompt `{m.prompt_version}` (no baseline)")
    else:
        c = comparison
        icon = _STATUS_ICON[c.status]
        lines.append(
            f"## {icon} LLM regression check: **{c.status.value.upper()}** "
            f"(`{c.baseline.metadata.prompt_version}` → `{m.prompt_version}`)"
        )
        lines.append(f"\n**{headline(c)}**\n")
        lines += [
            "| | baseline | candidate | Δ |",
            "|---|---|---|---|",
            f"| pass rate | {c.baseline_pass_rate:.1%} | {c.candidate_pass_rate:.1%} "
            f"| {c.delta:+.1%} |",
            f"| category accuracy | {c.baseline_accuracy:.1%} | {c.candidate_accuracy:.1%} "
            f"| {c.candidate_accuracy - c.baseline_accuracy:+.1%} |",
        ]
        if c.ci is not None:
            lines.append(
                f"\n{c.ci.confidence:.0%} bootstrap CI of Δ pass rate: "
                f"[{c.ci.low:+.1%}, {c.ci.high:+.1%}] · {c.n_common} paired cases"
            )
        if c.reasons:
            lines.append("")
            lines += [f"- {r}" for r in c.reasons]
        if c.regressions:
            lines += ["", "<details><summary>Regressed cases</summary>", ""]
            lines += ["| case | expected | before | after | judge |", "|---|---|---|---|---|"]
            for ch in c.regressions[:max_rows]:
                b, a = ch.baseline, ch.candidate
                after = a.predicted_category.value if a.predicted_category else "error"
                lines.append(
                    f"| `{ch.case_id}` | {b.expected_category.value} | "
                    f"{b.predicted_category.value if b.predicted_category else '-'} | {after} | "
                    f"{b.judge_score or '-'} → {a.judge_score or '-'} |"
                )
            if len(c.regressions) > max_rows:
                lines.append(f"\n… and {len(c.regressions) - max_rows} more (see the report).")
            lines.append("\n</details>")
    if drift is not None and drift.alert:
        lines.append(f"\n📉 **{drift.reason}**")
    cost = f"${s.cost_usd:.4f}" if s.cost_usd is not None else "n/a"
    lines.append(
        f"\n<sub>model `{m.model}` · judge `{m.judge_model or 'off'}` · dataset "
        f"{m.dataset_version} · {s.n_cases} cases · {s.n_errors} errors · cost {cost}"
        + (" · **SIMULATED (offline simulator, not real metrics)**" if m.simulated else "")
        + "</sub>"
    )
    if report_url:
        lines.append(f"\n[Full report]({report_url})")
    return "\n".join(lines) + "\n"
