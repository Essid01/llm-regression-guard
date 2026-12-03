# LLM Regression Guard

> CI/CD for LLM behaviour: every prompt or model change is evaluated against a
> human-written golden dataset, regressions are detected (with a significance test),
> the team is alerted on Slack and in the PR, and critical regressions block the merge.

**Status:** work in progress — Phase 0 (repository scaffolding). Measured results will
be published here once real evaluation runs exist. See [docs/PROGRESS.md](docs/PROGRESS.md).

## Feature under test

A customer-support e-mail classifier: reads an e-mail and returns a category
(`billing`, `technical`, `account`, `general`) plus a one-sentence summary.

## Quick start (development)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
make install                     # or: pip install -e ".[dev]"
cp .env.example .env             # then fill in the values
make check                       # lint + type-check + unit tests (no API key needed)
```
