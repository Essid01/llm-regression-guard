"""Golden dataset: format, validation, coverage report and version lock."""

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from llm_regression_guard.schemas import Category

SEMVER = r"^\d+\.\d+\.\d+$"


class DatasetError(ValueError):
    """The dataset file is missing, malformed or inconsistent."""


class Difficulty(StrEnum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class Language(StrEnum):
    EN = "en"
    FR = "fr"
    MIXED = "mixed"


class Tag(StrEnum):
    """Controlled vocabulary of edge cases, so coverage can be measured."""

    AMBIGUOUS = "ambiguous"
    SHORT = "short"
    LONG = "long"
    TYPOS = "typos"
    SARCASTIC = "sarcastic"
    MIXED_LANGUAGE = "mixed_language"
    ANGRY = "angry"
    MULTI_ISSUE = "multi_issue"
    INJECTION = "injection"


NonEmpty = Annotated[str, Field(min_length=1)]


class GoldenCase(BaseModel):
    """One human-written, human-verified test case."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: Annotated[str, Field(pattern=r"^[a-z][a-z0-9-]{2,40}$")]
    email: NonEmpty
    expected_category: Category
    # For genuinely ambiguous e-mails: other categories a careful human would also accept.
    acceptable_categories: tuple[Category, ...] = ()
    ideal_summary: NonEmpty
    expected_difficulty: Difficulty
    language: Language
    tags: tuple[Tag, ...] = ()
    notes: Annotated[str, Field(min_length=10)]

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if self.expected_category in self.acceptable_categories:
            raise ValueError("acceptable_categories must not repeat expected_category")
        if self.acceptable_categories and Tag.AMBIGUOUS not in self.tags:
            raise ValueError("a case with acceptable_categories must be tagged 'ambiguous'")
        if self.language is Language.MIXED and Tag.MIXED_LANGUAGE not in self.tags:
            raise ValueError("language 'mixed' requires the 'mixed_language' tag")
        return self

    def accepts(self, category: Category) -> bool:
        return category == self.expected_category or category in self.acceptable_categories


class GoldenDataset(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Annotated[str, Field(pattern=SEMVER)]
    created_at: date
    description: NonEmpty
    cases: tuple[GoldenCase, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_unique(self) -> Self:
        dup_ids = [i for i, n in Counter(c.id for c in self.cases).items() if n > 1]
        if dup_ids:
            raise ValueError(f"duplicate case ids: {dup_ids}")
        dup_emails = [
            e for e, n in Counter(_normalise(c.email) for c in self.cases).items() if n > 1
        ]
        if dup_emails:
            raise ValueError(f"{len(dup_emails)} duplicated e-mail(s), e.g. {dup_emails[0][:60]!r}")
        return self

    @property
    def content_hash(self) -> str:
        """Hash of the cases only: any change to a case must come with a version bump."""
        payload = [c.model_dump(mode="json") for c in self.cases]
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def by_id(self) -> dict[str, GoldenCase]:
        return {c.id: c for c in self.cases}


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def load_dataset(path: Path) -> GoldenDataset:
    if not path.is_file():
        raise DatasetError(f"dataset not found: {path}")
    try:
        return GoldenDataset.model_validate_json(path.read_text(encoding="utf-8"))
    except ValidationError as exc:
        raise DatasetError(f"{path}: invalid dataset:\n{exc}") from exc


# --------------------------------------------------------------------------- version lock


def lock_path(dataset_path: Path) -> Path:
    return dataset_path.with_name(dataset_path.stem + ".lock.json")


def write_lock(dataset: GoldenDataset, dataset_path: Path) -> Path:
    path = lock_path(dataset_path)
    data = {"version": dataset.version, "sha256": dataset.content_hash}
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path


def check_lock(dataset: GoldenDataset, dataset_path: Path) -> list[str]:
    """Errors if the cases changed while the version stayed the same."""
    path = lock_path(dataset_path)
    if not path.is_file():
        return [f"missing {path.name}: run `lrg dataset lock` after reviewing the dataset"]
    lock = json.loads(path.read_text(encoding="utf-8"))
    if lock.get("sha256") == dataset.content_hash:
        return (
            []
            if lock.get("version") == dataset.version
            else [
                f"version changed ({lock.get('version')} -> {dataset.version}) but cases did not; "
                "run `lrg dataset lock`"
            ]
        )
    if lock.get("version") == dataset.version:
        return [
            f"cases changed but version is still {dataset.version}: bump the version "
            "(the bar moved, old and new runs are not comparable), then run `lrg dataset lock`"
        ]
    return [f"dataset bumped to {dataset.version}: run `lrg dataset lock` to record it"]


# --------------------------------------------------------------------------- coverage


@dataclass(frozen=True)
class CoverageTargets:
    """Minimums that make the dataset a meaningful bar. Breaches are warnings."""

    min_cases: int = 60
    max_cases: int = 100
    min_per_category: int = 12
    min_share_per_language: float = 0.25  # for en and fr
    min_mixed_language: int = 3
    min_per_tag: dict[Tag, int] = field(
        default_factory=lambda: {
            Tag.AMBIGUOUS: 8,
            Tag.SHORT: 5,
            Tag.TYPOS: 5,
            Tag.SARCASTIC: 4,
            Tag.MIXED_LANGUAGE: 3,
        }
    )
    min_hard: int = 10


@dataclass(frozen=True)
class CoverageReport:
    total: int
    by_category: dict[str, int]
    by_language: dict[str, int]
    by_difficulty: dict[str, int]
    by_tag: dict[str, int]
    warnings: list[str]


def coverage(dataset: GoldenDataset, targets: CoverageTargets | None = None) -> CoverageReport:
    t = targets or CoverageTargets()
    cases = dataset.cases
    n = len(cases)
    by_category = {c.value: sum(x.expected_category is c for x in cases) for c in Category}
    by_language = {lang.value: sum(x.language is lang for x in cases) for lang in Language}
    by_difficulty = {d.value: sum(x.expected_difficulty is d for x in cases) for d in Difficulty}
    by_tag = {tag.value: sum(tag in x.tags for x in cases) for tag in Tag}

    warnings: list[str] = []
    if not t.min_cases <= n <= t.max_cases:
        warnings.append(f"{n} cases, target is {t.min_cases}-{t.max_cases}")
    for cat, count in by_category.items():
        if count < t.min_per_category:
            warnings.append(f"category {cat}: {count} cases < {t.min_per_category}")
    for lang in (Language.EN, Language.FR):
        if by_language[lang.value] < t.min_share_per_language * n:
            warnings.append(
                f"language {lang.value}: {by_language[lang.value]} cases "
                f"< {t.min_share_per_language:.0%} of the dataset"
            )
    if by_language[Language.MIXED.value] < t.min_mixed_language:
        warnings.append(f"mixed-language: {by_language['mixed']} cases < {t.min_mixed_language}")
    for tag, minimum in t.min_per_tag.items():
        if by_tag[tag.value] < minimum:
            warnings.append(f"tag {tag.value}: {by_tag[tag.value]} cases < {minimum}")
    if by_difficulty[Difficulty.HARD.value] < t.min_hard:
        warnings.append(f"hard cases: {by_difficulty['hard']} < {t.min_hard}")
    return CoverageReport(n, by_category, by_language, by_difficulty, by_tag, warnings)


def few_shot_leaks(dataset: GoldenDataset, few_shot_emails: list[str]) -> list[str]:
    """Case ids whose e-mail is also a few-shot example (the answer would be in the prompt)."""
    shots = {_normalise(e) for e in few_shot_emails}
    return [c.id for c in dataset.cases if _normalise(c.email) in shots]
