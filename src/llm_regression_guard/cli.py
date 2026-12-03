"""Command-line interface: ``lrg <command>`` (or ``python -m llm_regression_guard``)."""

import argparse
import asyncio
import sys
from collections.abc import Sequence
from pathlib import Path

from llm_regression_guard.classifier import classify_email
from llm_regression_guard.config import Settings, get_settings
from llm_regression_guard.dataset import (
    DatasetError,
    check_lock,
    coverage,
    few_shot_leaks,
    load_dataset,
    write_lock,
)
from llm_regression_guard.llm.anthropic_client import AnthropicClient
from llm_regression_guard.llm.base import LLMClient, LLMError
from llm_regression_guard.llm.cache import CachedLLMClient
from llm_regression_guard.logging_setup import setup_logging
from llm_regression_guard.prompts import PromptError, active_version, list_versions, load_prompt


def build_client(settings: Settings, *, use_cache: bool | None = None) -> LLMClient:
    """Real Anthropic client, wrapped in the disk cache unless disabled."""
    client: LLMClient = AnthropicClient(
        settings.anthropic_api_key, max_retries=settings.max_retries
    )
    cache = settings.llm_cache_enabled if use_cache is None else use_cache
    if cache:
        client = CachedLLMClient(client, settings.cache_dir)
    return client


def _cmd_prompts(args: argparse.Namespace, settings: Settings) -> int:
    active = active_version(settings.prompts_dir)
    for version in list_versions(settings.prompts_dir):
        prompt = load_prompt(version, settings.prompts_dir)
        marker = "*" if version == active else " "
        summary = prompt.description.strip()[:70]
        print(f"{marker} {version}  {prompt.short_hash}  {prompt.created_at}  {summary}")
    return 0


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
    return 0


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
        return 1
    print("  OK")
    return 0


def _cmd_dataset_lock(args: argparse.Namespace, settings: Settings) -> int:
    path = args.path or settings.dataset_path
    dataset = load_dataset(path)
    lock = write_lock(dataset, path)
    print(f"locked dataset {dataset.version} ({dataset.content_hash[:12]}) in {lock}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lrg", description="LLM Regression Guard")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prompts", help="list prompt versions (* = active)")
    p.set_defaults(func=_cmd_prompts)

    p = sub.add_parser("classify", help="classify one e-mail (real API call)")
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

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = get_settings()
    setup_logging(settings.log_level)
    try:
        code: int = args.func(args, settings)
    except (PromptError, DatasetError, LLMError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return code


if __name__ == "__main__":
    raise SystemExit(main())
