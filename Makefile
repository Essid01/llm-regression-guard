# Developer commands. Targets for eval / report / compare are added in their phases.
PYTHON ?= python

.PHONY: help install lint format typecheck test check clean

help:
	@echo "install    Install the package in editable mode with dev dependencies"
	@echo "lint       Run ruff (lint + format check)"
	@echo "format     Auto-format and auto-fix with ruff"
	@echo "typecheck  Run mypy (strict)"
	@echo "test       Run unit tests (mocked LLM, no API key needed)"
	@echo "check      lint + typecheck + test (what CI runs)"

install:
	$(PYTHON) -m pip install -e ".[dev]"

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

format:
	$(PYTHON) -m ruff check --fix .
	$(PYTHON) -m ruff format .

typecheck:
	$(PYTHON) -m mypy

test:
	$(PYTHON) -m pytest -m "not live"

check: lint typecheck test

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist *.egg-info
