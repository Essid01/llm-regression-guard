"""Orchestration: run an evaluation, persist it, resolve and compare with a baseline."""

import hashlib
import logging
import os
import re
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path

from llm_regression_guard.compare import Comparison, Thresholds, compare_runs
from llm_regression_guard.config import Settings
from llm_regression_guard.dataset import GoldenDataset
from llm_regression_guard.llm.anthropic_client import AnthropicClient
from llm_regression_guard.llm.base import LLMClient
from llm_regression_guard.llm.cache import CachedLLMClient
from llm_regression_guard.llm.simulated import SimulatedLLMClient
from llm_regression_guard.prompts import PromptConfig, load_prompt
from llm_regression_guard.results import RunMetadata, RunRecord, summarise
from llm_regression_guard.runner import EvalConfig, run_evaluation
from llm_regression_guard.storage import RunStore

logger = logging.getLogger(__name__)
_RUN_ID = re.compile(r"^\d{8}T\d{6}Z-")


def build_client(settings: Settings, *, use_cache: bool | None = None) -> LLMClient:
    """The configured provider, wrapped in the disk cache unless disabled."""
    if settings.llm_provider == "simulated":
        return SimulatedLLMClient()
    client: LLMClient = AnthropicClient(
        settings.anthropic_api_key, max_retries=settings.max_retries
    )
    if settings.llm_cache_enabled if use_cache is None else use_cache:
        client = CachedLLMClient(client, settings.cache_dir)
    return client


def thresholds_from(settings: Settings) -> Thresholds:
    return Thresholds(
        warn=settings.warn_threshold,
        critical=settings.critical_threshold,
        alpha=settings.significance_level,
        require_significance=settings.require_significance,
    )


def current_git_sha() -> str | None:
    if sha := os.environ.get("GITHUB_SHA"):
        return sha
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def _checkpoint_path(
    runs_dir: Path, prompt: PromptConfig, dataset: GoldenDataset, cfg: EvalConfig
) -> Path:
    """Same prompt + dataset + models => same checkpoint: an interrupted run resumes by itself."""
    key = f"{prompt.content_hash}|{dataset.content_hash}|{cfg.model}|{cfg.judge_model}"
    return runs_dir / f".partial-{hashlib.sha256(key.encode()).hexdigest()[:16]}.jsonl"


async def execute_run(
    *,
    dataset: GoldenDataset,
    prompt: PromptConfig,
    client: LLMClient,
    cfg: EvalConfig,
    store: RunStore,
    label: str = "",
    simulated: bool = False,
    limit: int | None = None,
) -> RunRecord:
    cases = list(dataset.cases[:limit] if limit else dataset.cases)
    checkpoint = _checkpoint_path(store.runs_dir, prompt, dataset, cfg)
    started = datetime.now(UTC)
    results = await run_evaluation(cases, prompt, client, client, cfg, checkpoint=checkpoint)
    run = RunRecord(
        metadata=RunMetadata(
            run_id=f"{started:%Y%m%dT%H%M%SZ}-{prompt.version}-{uuid.uuid4().hex[:6]}",
            created_at=started,
            label=label,
            prompt_version=prompt.version,
            prompt_hash=prompt.content_hash,
            model=cfg.model,
            judge_model=cfg.judge_model,
            dataset_version=dataset.version,
            dataset_hash=dataset.content_hash,
            git_sha=current_git_sha(),
            simulated=simulated,
        ),
        summary=summarise(results),
        results=results,
    )
    store.save(run)
    checkpoint.unlink(missing_ok=True)  # completed: next run with this config starts fresh
    logger.info(
        "run saved",
        extra={"run_id": run.metadata.run_id, "pass_rate": run.summary.pass_rate},
    )
    return run


async def resolve_baseline(
    ref: str,
    *,
    candidate: RunRecord,
    dataset: GoldenDataset,
    client: LLMClient,
    cfg: EvalConfig,
    store: RunStore,
    settings: Settings,
    limit: int | None = None,
) -> RunRecord | None:
    """``none`` | ``auto`` (previous stored run of the same prompt) | run id | prompt (vN / .yaml).

    A prompt reference is evaluated now (cached calls are free): that is what CI does, since
    it has no persistent history to read a baseline from.
    """
    if ref == "none":
        return None
    simulated = candidate.metadata.simulated
    if ref == "auto":
        for row in store.history(
            limit=10,
            prompt_version=candidate.metadata.prompt_version,
            dataset_hash=dataset.content_hash,
            model=cfg.model,
            judge_model=cfg.judge_model,
            include_simulated=simulated,
        ):
            if row["run_id"] != candidate.metadata.run_id:
                return store.load(row["run_id"])
        return None
    if _RUN_ID.match(ref):
        return store.load(ref)
    prompt = load_prompt(ref, settings.prompts_dir)
    return await execute_run(
        dataset=dataset, prompt=prompt, client=client, cfg=cfg, store=store,
        label="baseline", simulated=simulated, limit=limit,
    )  # fmt: skip


def compare(baseline: RunRecord, candidate: RunRecord, settings: Settings) -> Comparison:
    return compare_runs(baseline, candidate, thresholds_from(settings))
