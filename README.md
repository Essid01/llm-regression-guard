# LLM Regression Guard

[![CI](https://github.com/Essid01/llm-regression-guard/actions/workflows/ci.yml/badge.svg)](https://github.com/Essid01/llm-regression-guard/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> CI/CD for LLM behaviour: every prompt or model change is evaluated against a
> human-written golden dataset, regressions are detected (with a significance test),
> the team is alerted on Slack and in the PR, and critical regressions block the merge.

**Status:** work in progress — Phase 1 (feature under test). Measured results will
be published here once real evaluation runs exist. See [docs/PROGRESS.md](docs/PROGRESS.md).

## Feature under test

A customer-support e-mail classifier: reads an e-mail and returns a category
(`billing`, `technical`, `account`, `general`) plus a one-sentence summary.

## Quick start (development)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
make install                     # or: pip install -e ".[dev]"
pre-commit install               # secret scan + lint before every commit
cp .env.example .env             # then fill in the values
make check                       # lint + type-check + unit tests (no API key needed)
```

## Security

No secret is ever committed: keys come from environment variables or GitHub Secrets,
gitleaks scans every commit (locally and in CI), and the golden dataset contains only
fictional data. See [SECURITY.md](SECURITY.md).
