"""Tests for the golden dataset format, coverage report and version lock."""

import json
from pathlib import Path
from typing import Any

import pytest

from llm_regression_guard.dataset import (
    CoverageTargets,
    DatasetError,
    GoldenDataset,
    Tag,
    check_lock,
    coverage,
    few_shot_leaks,
    load_dataset,
    write_lock,
)
from llm_regression_guard.schemas import Category

FIXTURE = Path(__file__).parent / "fixtures" / "mini_dataset.json"


def raw() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return data


def test_fixture_loads() -> None:
    ds = load_dataset(FIXTURE)
    assert len(ds.cases) == 8
    ambiguous = ds.by_id()["fx-ambiguous-001"]
    assert ambiguous.accepts(Category.BILLING)
    assert ambiguous.accepts(Category.ACCOUNT)
    assert not ambiguous.accepts(Category.GENERAL)


def mutate_first_case(**changes: Any) -> dict[str, Any]:
    data = raw()
    data["cases"][0].update(changes)
    return data


@pytest.mark.parametrize(
    "data",
    [
        mutate_first_case(id="Bad ID"),
        mutate_first_case(expected_category="sales"),
        mutate_first_case(notes="short"),
        mutate_first_case(email=""),
        mutate_first_case(unknown_field=1),
        mutate_first_case(acceptable_categories=["billing"]),  # repeats expected
        mutate_first_case(acceptable_categories=["account"]),  # not tagged ambiguous
        mutate_first_case(language="mixed"),  # missing mixed_language tag
        mutate_first_case(tags=["funny"]),  # outside the vocabulary
        mutate_first_case(id="fx-billing-002"),  # duplicate id
        mutate_first_case(email=raw()["cases"][2]["email"].upper()),  # duplicate e-mail
        {**raw(), "version": "1.0"},
        {**raw(), "cases": []},
    ],
)
def test_invalid_datasets_are_rejected(data: dict[str, Any], tmp_path: Path) -> None:
    path = tmp_path / "ds.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(DatasetError):
        load_dataset(path)


def test_missing_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="not found"):
        load_dataset(tmp_path / "nope.json")


def test_coverage_counts_and_warnings() -> None:
    report = coverage(load_dataset(FIXTURE))
    assert report.total == 8
    assert report.by_category == {"billing": 3, "technical": 2, "account": 2, "general": 1}
    assert report.by_language == {"en": 6, "fr": 1, "mixed": 1}
    assert report.by_tag[Tag.SARCASTIC.value] == 1
    assert any("8 cases" in w for w in report.warnings)


def test_coverage_passes_with_relaxed_targets() -> None:
    relaxed = CoverageTargets(
        min_cases=1,
        min_per_category=1,
        min_share_per_language=0.1,
        min_mixed_language=1,
        min_per_tag={},
        min_hard=1,
    )
    assert coverage(load_dataset(FIXTURE), relaxed).warnings == []


def test_lock_detects_edits_without_version_bump(tmp_path: Path) -> None:
    path = tmp_path / "dataset.json"
    path.write_text(FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")
    ds = load_dataset(path)
    assert "missing" in check_lock(ds, path)[0]

    write_lock(ds, path)
    assert check_lock(ds, path) == []

    edited = GoldenDataset.model_validate(mutate_first_case(ideal_summary="Changed."))
    assert "bump the version" in check_lock(edited, path)[0]

    bumped = GoldenDataset.model_validate(
        {**mutate_first_case(ideal_summary="Changed."), "version": "0.2.0"}
    )
    assert "lrg dataset lock" in check_lock(bumped, path)[0]


def test_hash_ignores_metadata_but_not_cases() -> None:
    a = GoldenDataset.model_validate(raw())
    b = GoldenDataset.model_validate({**raw(), "description": "other"})
    c = GoldenDataset.model_validate(mutate_first_case(notes="A different note here."))
    assert a.content_hash == b.content_hash
    assert a.content_hash != c.content_hash


def test_few_shot_leak_detection() -> None:
    ds = load_dataset(FIXTURE)
    leaked = few_shot_leaks(ds, ["  I forgot my password and the reset e-mail   never arrives. "])
    assert leaked == ["fx-account-001"]
