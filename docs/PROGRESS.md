# Progress log

## Status

| Phase | Description | Status |
|---|---|---|
| 0 | Repository scaffolding (tooling, CI) | done, awaiting first commit |
| 1 | Feature under test + versioned prompts | plan proposed |
| 2 | Golden dataset (human-written) | not started |
| 3 | Evaluation engine + comparison + significance test | not started |
| 4 | HTML report, Slack alerts, slow-drift detection | not started |
| 5 | GitHub Actions integration (PR comment, merge blocking) | not started |
| 6 | Docker, README, demo scenario | not started |

## Decisions

- **2026-12-03** — `src/` layout, package `llm_regression_guard`, built with hatchling.
  Avoids accidentally importing the local folder instead of the installed package in tests.
- **2026-12-03** — Tooling: ruff (lint + format), mypy `--strict`, pytest. Tests marked
  `live` (real API calls) are excluded from `make test` and from standard CI.
- **2026-12-03** — Runtime dependencies are added only in the phase that uses them.
- **2026-12-03** — CI matrix on Python 3.11 and 3.12, no secrets in the standard CI job.

## Open questions

- Model IDs for `LLM_MODEL` / `JUDGE_MODEL` (to verify on the official docs in Phase 1).
- Structured output library: `instructor` vs. the SDK's native structured outputs (Phase 1).

## Next step

Validate the Phase 1 plan, then implement it.
