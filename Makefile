# Developer commands. `make help` lists them.
PYTHON ?= python
LRG ?= $(PYTHON) -m llm_regression_guard
PROMPT ?= active
A ?= v1
B ?= v2

.PHONY: help install lint format typecheck test check eval report compare history \
        dataset-check dataset-lock demo docker-build docker-demo clean

help:
	@echo "install        Install the package in editable mode with dev dependencies"
	@echo "lint           Run ruff (lint + format check)"
	@echo "format         Auto-format and auto-fix with ruff"
	@echo "typecheck      Run mypy (strict)"
	@echo "test           Run unit tests (mocked LLM, no API key needed)"
	@echo "check          lint + typecheck + test (what CI runs)"
	@echo "eval           Evaluate PROMPT (default: active) vs its previous run, real API"
	@echo "report         Rebuild the HTML report of the latest run"
	@echo "compare        Compare stored runs: make compare A=v1 B=v2"
	@echo "history        List stored runs"
	@echo "dataset-check  Validate the golden dataset (format, version lock, coverage)"
	@echo "dataset-lock   Record the reviewed dataset version"
	@echo "demo           Offline demo (simulator, no API key): v2 -> v3, dry-run alert"
	@echo "docker-demo    Same demo inside Docker"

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

eval:
	$(LRG) eval --prompt $(PROMPT) --dry-run

report:
	$(LRG) report latest

compare:
	$(LRG) compare $(A) $(B)

history:
	$(LRG) history

dataset-check:
	$(LRG) dataset check

dataset-lock:
	$(LRG) dataset lock

demo:
	LLM_PROVIDER=simulated RUNS_DIR=runs/demo REPORTS_DIR=reports/demo \
	  $(LRG) eval --prompt v3 --baseline v2 --dataset tests/fixtures/mini_dataset.json \
	  --dry-run --fail-on never

docker-build:
	docker compose build

docker-demo:
	docker compose run --rm demo

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist *.egg-info
