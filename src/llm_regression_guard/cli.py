"""Command-line interface: ``lrg <command>`` (or ``python -m llm_regression_guard``)."""

import argparse
import asyncio
import sys
from collections.abc import Sequence
from pathlib import Path

from llm_regression_guard.classifier import classify_email
from llm_regression_guard.compare import Comparison, Status
from llm_regression_guard.config import Settings, get_settings
from llm_regression_guard.dataset import (
    DatasetError,
    check_lock,
    coverage,
    few_shot_leaks,
    load_dataset,
    write_lock,
)
from llm_regression_guard.llm.base import LLMError
from llm_regression_guard.logging_setup import setup_logging
from llm_regression_guard.pipeline import build_client, compare, execute_run, resolve_baseline
from llm_regression_guard.prompts import PromptError, active_version, list_versions, load_prompt
from llm_regression_guard.results import RunRecord
from llm_regression_guard.runner import EvalConfig
from llm_regression_guard.storage import RunStore

# Exit codes, so CI can block a merge on a critical regression only.
EXIT_OK, EXIT_REGRESSION, EXIT_USAGE = 0, 1, 2


def _pct(x: float) -> str:
    return f"{x:.1%}"


def _cmd_prompts(args: argparse.Namespace, settings: Settings) -> int:
    active = active_version(settings.prompts_dir)
    for version in list_versions(settings.prompts_dir):
        prompt = load_prompt(version, settings.prompts_dir)
        marker = "*" if version == active else " "
        summary = prompt.description.strip()[:70]
        print(f"{marker} {version}  {prompt.short_hash}  {prompt.created_at}  {summary}")
    return EXIT_OK


def _cmd_classify(args: argparse.Namespace, settings: Settings) -> int:
    prompt = load_prompt(args.prompt, settings.prompts_dir)
    email = sys.stdin.read() if args.email == "-" else args.email
    client = build_client(settings)
    result = asyncio.run(classify_email(client, prompt, email, settings.llm_model))
    print(result.output.model_dump_json(indent=2))
    print(
        f"[{prompt.version} | {result.model} | {result.latency_s:.2f}s | "
        f"{result.input_tokens}+{result.output_tokens} tokens | cached={result.cached}]",
        file=sys.stderr,
    )
    return EXIT_OK


# --------------------------------------------------------------------------- dataset


def _cmd_dataset_check(args: argparse.Namespace, settings: Settings) -> int:
    path = args.path or settings.dataset_path
    dataset = load_dataset(path)
    errors = check_lock(dataset, path)
    shots = [
        ex.email
        for v in list_versions(settings.prompts_dir)
        for ex in load_prompt(v, settings.prompts_dir).few_shot
    ]
    leaks = few_shot_leaks(dataset, shots)
    if leaks:
        errors.append(f"cases also used as few-shot examples (test leakage): {leaks}")

    report = coverage(dataset)
    print(f"dataset {dataset.version}  ({report.total} cases, sha256 {dataset.content_hash[:12]})")
    for title, counts in (
        ("category", report.by_category),
        ("language", report.by_language),
        ("difficulty", report.by_difficulty),
        ("tag", report.by_tag),
    ):
        print(f"  {title:<10} " + "  ".join(f"{k}={v}" for k, v in counts.items()))
    for warning in report.warnings:
        print(f"  coverage warning: {warning}")
    for error in errors:
        print(f"  ERROR: {error}")
    if errors or (args.strict and report.warnings):
        return EXIT_REGRESSION
    print("  OK")
    return EXIT_OK


def _cmd_dataset_lock(args: argparse.Namespace, settings: Settings) -> int:
    path = args.path or settings.dataset_path
    dataset = load_dataset(path)
    lock = write_lock(dataset, path)
    print(f"locked dataset {dataset.version} ({dataset.content_hash[:12]}) in {lock}")
    return EXIT_OK


# --------------------------------------------------------------------------- eval / compare


def _eval_config(args: argparse.Namespace, settings: Settings) -> EvalConfig:
    return EvalConfig(
        model=settings.llm_model,
        judge_model=None if args.no_judge else settings.judge_model,
        min_judge_score=settings.min_judge_score,
        concurrency=settings.max_concurrency,
        judge_effort=settings.judge_effort,
    )


def print_run(run: RunRecord) -> None:
    m, s = run.metadata, run.summary
    tag = "  [SIMULATED]" if m.simulated else ""
    print(f"run {m.run_id}{tag}")
    print(
        f"  prompt {m.prompt_version} ({m.prompt_hash[:12]})  "
        f"model {m.model}  judge {m.judge_model}"
    )
    print(f"  dataset {m.dataset_version} ({m.dataset_hash[:12]})  {s.n_cases} cases")
    judge = f"{s.mean_judge_score:.2f}" if s.mean_judge_score is not None else "n/a"
    cost = f"${s.cost_usd:.4f}" if s.cost_usd is not None else "n/a"
    p50 = f"{s.latency_p50_s:.2f}s" if s.latency_p50_s is not None else "n/a"
    print(
        f"  pass {_pct(s.pass_rate)}  accuracy {_pct(s.accuracy)}  judge {judge}/5  "
        f"errors {s.n_errors}  p50 {p50}  tokens {s.input_tokens}+{s.output_tokens}  cost {cost}"
    )


def print_comparison(c: Comparison) -> None:
    print(
        f"compare {c.baseline.metadata.prompt_version} -> {c.candidate.metadata.prompt_version} "
        f"on {c.n_common} cases: STATUS {c.status.value.upper()}"
    )
    print(
        f"  pass rate {_pct(c.baseline_pass_rate)} -> {_pct(c.candidate_pass_rate)} "
        f"({c.delta:+.1%})   accuracy {_pct(c.baseline_accuracy)} -> {_pct(c.candidate_accuracy)}"
    )
    if c.ci is not None:
        print(
            f"  McNemar p = {c.p_value:.3f}   {c.ci.confidence:.0%} bootstrap CI of delta "
            f"[{c.ci.low:+.1%}, {c.ci.high:+.1%}]"
        )
    print("  per category: " + "  ".join(f"{k} {v:+.1%}" for k, v in c.per_category_delta.items()))
    print(f"  {len(c.regressions)} regression(s), {len(c.improvements)} improvement(s)")
    for change in c.regressions:
        b, n = change.baseline, change.candidate
        err = f"  error: {n.error}" if n.error else ""
        print(
            f"    - {change.case_id}: {b.predicted_category} (judge {b.judge_score}) -> "
            f"{n.predicted_category} (judge {n.judge_score}){err}"
        )
    for reason in c.reasons:
        print(f"  * {reason}")


def _exit_code(status: Status, fail_on: str) -> int:
    if fail_on == "never":
        return EXIT_OK
    if status is Status.FAIL or (fail_on == "warning" and status is Status.WARNING):
        return EXIT_REGRESSION
    return EXIT_OK


async def _eval(args: argparse.Namespace, settings: Settings) -> int:
    dataset = load_dataset(args.dataset or settings.dataset_path)
    prompt = load_prompt(args.prompt, settings.prompts_dir)
    client = build_client(settings, use_cache=False if args.no_cache else None)
    cfg = _eval_config(args, settings)
    store = RunStore(settings.runs_dir)
    simulated = settings.llm_provider == "simulated"
    if cfg.judge_model and not settings.judge_is_independent:
        print("warning: JUDGE_MODEL == LLM_MODEL, the model grades itself", file=sys.stderr)

    candidate = await execute_run(
        dataset=dataset, prompt=prompt, client=client, cfg=cfg, store=store,
        label=args.label, simulated=simulated, limit=args.limit,
    )  # fmt: skip
    print_run(candidate)
    baseline = await resolve_baseline(
        args.baseline, candidate=candidate, dataset=dataset, client=client, cfg=cfg,
        store=store, settings=settings, limit=args.limit,
    )  # fmt: skip
    if baseline is None:
        print("no baseline to compare with")
        return EXIT_OK
    comparison = compare(baseline, candidate, settings)
    store.set_status(candidate.metadata.run_id, comparison.status.value)
    print_comparison(comparison)
    return _exit_code(comparison.status, args.fail_on)


def _cmd_eval(args: argparse.Namespace, settings: Settings) -> int:
    return asyncio.run(_eval(args, settings))


def _resolve_stored(ref: str, store: RunStore, settings: Settings) -> RunRecord:
    """A run id, or a prompt version (its latest stored run)."""
    if ref[:1].isdigit():
        return store.load(ref)
    run = store.latest(prompt_version=ref, include_simulated=settings.llm_provider == "simulated")
    if run is None:
        raise PromptError(f"no stored run for {ref!r}: run `lrg eval --prompt {ref}` first")
    return run


def _cmd_compare(args: argparse.Namespace, settings: Settings) -> int:
    store = RunStore(settings.runs_dir)
    comparison = compare(
        _resolve_stored(args.baseline, store, settings),
        _resolve_stored(args.candidate, store, settings),
        settings,
    )
    print_comparison(comparison)
    return _exit_code(comparison.status, args.fail_on)


def _cmd_history(args: argparse.Namespace, settings: Settings) -> int:
    store = RunStore(settings.runs_dir)
    rows = store.history(limit=args.limit, include_simulated=args.all)
    for r in reversed(rows):
        judge = f"{r['mean_judge_score']:.2f}" if r["mean_judge_score"] is not None else " n/a"
        sim = " SIM" if r["simulated"] else ""
        print(
            f"{r['run_id']:<34} {r['prompt_version']:<4} {r['model']:<18} "
            f"ds {r['dataset_version']:<7} pass {r['pass_rate']:6.1%}  "
            f"acc {r['accuracy']:6.1%}  judge {judge}  {r['status'] or '-'}{sim}"
        )
    return EXIT_OK


# --------------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lrg", description="LLM Regression Guard")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prompts", help="list prompt versions (* = active)")
    p.set_defaults(func=_cmd_prompts)

    p = sub.add_parser("classify", help="classify one e-mail")
    p.add_argument("email", help="e-mail text, or '-' to read stdin")
    p.add_argument("--prompt", default="active", help="vN, 'active' or a .yaml path")
    p.set_defaults(func=_cmd_classify)

    ds = sub.add_parser("dataset", help="golden dataset tools")
    ds_sub = ds.add_subparsers(dest="dataset_command", required=True)
    p = ds_sub.add_parser("check", help="validate format, version lock, leakage and coverage")
    p.add_argument("--path", type=Path, default=None)
    p.add_argument("--strict", action="store_true", help="fail on coverage warnings too")
    p.set_defaults(func=_cmd_dataset_check)
    p = ds_sub.add_parser("lock", help="record the reviewed dataset version and hash")
    p.add_argument("--path", type=Path, default=None)
    p.set_defaults(func=_cmd_dataset_lock)

    p = sub.add_parser("eval", help="evaluate a prompt on the golden dataset")
    p.add_argument("--prompt", default="active", help="vN, 'active' or a .yaml path")
    p.add_argument(
        "--baseline",
        default="auto",
        help="'auto' (previous run of this prompt), 'none', a run id, or a prompt to evaluate now",
    )
    p.add_argument("--dataset", type=Path, default=None)
    p.add_argument("--limit", type=int, default=None, help="only the first N cases (smoke test)")
    p.add_argument("--label", default="", help="free text stored with the run")
    p.add_argument("--no-judge", action="store_true", help="skip summary grading (cheaper)")
    p.add_argument("--no-cache", action="store_true", help="always call the API")
    p.add_argument("--fail-on", choices=["critical", "warning", "never"], default="critical")
    p.set_defaults(func=_cmd_eval)

    p = sub.add_parser("compare", help="compare two stored runs (run ids or prompt versions)")
    p.add_argument("baseline")
    p.add_argument("candidate")
    p.add_argument("--fail-on", choices=["critical", "warning", "never"], default="never")
    p.set_defaults(func=_cmd_compare)

    p = sub.add_parser("history", help="list stored runs")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--all", action="store_true", help="include simulated runs")
    p.set_defaults(func=_cmd_history)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = get_settings()
    setup_logging(settings.log_level)
    try:
        code: int = args.func(args, settings)
    except (PromptError, DatasetError, LLMError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    return code


if __name__ == "__main__":
    raise SystemExit(main())
