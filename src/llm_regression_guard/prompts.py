"""Versioned prompt configurations, stored as YAML files in ``prompts/classifier/``."""

import hashlib
import json
import re
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import ConfigDict, Field, TypeAdapter, ValidationError
from pydantic.dataclasses import dataclass

from llm_regression_guard.schemas import Category

PROMPT_FAMILY = "classifier"
ACTIVE_FILE = "active.yaml"
_VERSION_RE = re.compile(r"^v(\d+)$")

Effort = Literal["low", "medium", "high", "xhigh", "max"]


NonEmpty = Annotated[str, Field(min_length=1)]


class PromptError(ValueError):
    """Raised when a prompt file is missing or invalid."""


_FROZEN = ConfigDict(extra="forbid")


@dataclass(frozen=True, config=_FROZEN)
class FewShotExample:
    """One worked example shown to the model before the real e-mail."""

    email: NonEmpty
    category: Category
    summary: NonEmpty


@dataclass(frozen=True, config=_FROZEN)
class ModelParams:
    """Generation parameters. No temperature: the current API rejects sampling parameters."""

    max_tokens: int = Field(default=2048, ge=16, le=64_000)
    effort: Effort | None = None


@dataclass(frozen=True, config=_FROZEN)
class PromptConfig:
    """A complete, immutable prompt version consumed by the evaluation pipeline."""

    version: Annotated[str, Field(pattern=_VERSION_RE.pattern)]
    created_at: date
    description: NonEmpty
    system_prompt: NonEmpty
    few_shot: tuple[FewShotExample, ...] = ()
    params: ModelParams = Field(default_factory=ModelParams)

    @property
    def content_hash(self) -> str:
        """SHA-256 of the canonical content: detects edits made without a version bump."""
        payload = _ADAPTER.dump_python(self, mode="json")
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @property
    def short_hash(self) -> str:
        return self.content_hash[:12]


_ADAPTER: TypeAdapter[PromptConfig] = TypeAdapter(PromptConfig)


def parse_prompt(text: str, source: str = "<string>") -> PromptConfig:
    """Parse and validate a prompt from YAML text."""
    try:
        data: Any = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise PromptError(f"{source}: invalid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise PromptError(f"{source}: expected a YAML mapping at the top level")
    try:
        return _ADAPTER.validate_python(data)
    except ValidationError as exc:
        raise PromptError(f"{source}: invalid prompt config:\n{exc}") from exc


def load_prompt_file(path: Path) -> PromptConfig:
    """Load a prompt from a YAML file and check that its version matches the file name."""
    if not path.is_file():
        raise PromptError(f"prompt file not found: {path}")
    prompt = parse_prompt(path.read_text(encoding="utf-8"), source=str(path))
    if path.stem.startswith("v") and path.stem != prompt.version:
        raise PromptError(f"{path}: file name says {path.stem!r} but version is {prompt.version!r}")
    return prompt


def prompt_family_dir(prompts_dir: Path) -> Path:
    return prompts_dir / PROMPT_FAMILY


def load_prompt(ref: str, prompts_dir: Path) -> PromptConfig:
    """Load a prompt by version (``v2``), by path (``x.yaml``) or ``active``."""
    if ref.endswith((".yaml", ".yml")):
        return load_prompt_file(Path(ref))
    if ref == "active":
        ref = active_version(prompts_dir)
    if not _VERSION_RE.match(ref):
        raise PromptError(
            f"invalid prompt reference {ref!r}: expected vN, 'active' or a .yaml path"
        )
    return load_prompt_file(prompt_family_dir(prompts_dir) / f"{ref}.yaml")


def list_versions(prompts_dir: Path) -> list[str]:
    """All prompt versions on disk, in numeric order (v2 before v10)."""
    versions = [
        p.stem for p in prompt_family_dir(prompts_dir).glob("v*.yaml") if _VERSION_RE.match(p.stem)
    ]
    return sorted(versions, key=lambda v: int(v[1:]))


def active_version(prompts_dir: Path) -> str:
    """The version currently in production, declared in ``prompts/classifier/active.yaml``."""
    path = prompt_family_dir(prompts_dir) / ACTIVE_FILE
    if not path.is_file():
        raise PromptError(f"missing {path}")
    data: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    version = data.get("active") if isinstance(data, dict) else None
    if not isinstance(version, str) or not _VERSION_RE.match(version):
        raise PromptError(f"{path}: expected 'active: vN'")
    return version
