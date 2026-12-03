"""Tests for versioned prompt loading."""

from pathlib import Path

import pytest

from llm_regression_guard.prompts import (
    PromptError,
    active_version,
    list_versions,
    load_prompt,
    parse_prompt,
)
from llm_regression_guard.schemas import Category

REPO_PROMPTS = Path(__file__).resolve().parents[1] / "prompts"

MINIMAL = """
version: v7
created_at: 2026-01-01
description: test
system_prompt: Classify.
"""


def test_repository_prompts_all_load() -> None:
    versions = list_versions(REPO_PROMPTS)
    assert versions == ["v1", "v2", "v3"]
    hashes = {load_prompt(v, REPO_PROMPTS).content_hash for v in versions}
    assert len(hashes) == 3, "every version must have distinct content"


def test_active_version_points_to_existing_prompt() -> None:
    version = active_version(REPO_PROMPTS)
    assert load_prompt("active", REPO_PROMPTS).version == version


def test_v2_few_shot_is_parsed_into_typed_examples() -> None:
    prompt = load_prompt("v2", REPO_PROMPTS)
    assert prompt.params.effort == "low"
    assert {ex.category for ex in prompt.few_shot} == set(Category)


def test_minimal_prompt_gets_defaults() -> None:
    prompt = parse_prompt(MINIMAL)
    assert prompt.few_shot == ()
    assert prompt.params.max_tokens == 2048
    assert prompt.params.effort is None


def test_hash_is_stable_and_content_sensitive() -> None:
    a = parse_prompt(MINIMAL)
    b = parse_prompt(MINIMAL)
    c = parse_prompt(MINIMAL.replace("Classify.", "Classify!"))
    assert a.content_hash == b.content_hash
    assert a.content_hash != c.content_hash


@pytest.mark.parametrize(
    "text",
    [
        "just a string",
        "version: v1\n",  # missing fields
        MINIMAL.replace("v7", "seven"),  # bad version format
        MINIMAL + "temperature: 0\n",  # unknown field
        MINIMAL + "params:\n  temperature: 0\n",  # sampling params are rejected
        MINIMAL + "few_shot:\n  - email: hi\n    category: sales\n    summary: x\n",
        "version: [unclosed",
    ],
)
def test_invalid_prompts_are_rejected(text: str) -> None:
    with pytest.raises(PromptError):
        parse_prompt(text)


def test_file_name_must_match_version(tmp_path: Path) -> None:
    family = tmp_path / "classifier"
    family.mkdir()
    (family / "v1.yaml").write_text(MINIMAL, encoding="utf-8")  # declares v7
    with pytest.raises(PromptError, match="file name"):
        load_prompt("v1", tmp_path)


def test_versions_sort_numerically(tmp_path: Path) -> None:
    family = tmp_path / "classifier"
    family.mkdir()
    for v in ("v10", "v2", "v1"):
        (family / f"{v}.yaml").write_text(MINIMAL.replace("v7", v), encoding="utf-8")
    assert list_versions(tmp_path) == ["v1", "v2", "v10"]


def test_unknown_reference_is_rejected() -> None:
    with pytest.raises(PromptError):
        load_prompt("latest", REPO_PROMPTS)
