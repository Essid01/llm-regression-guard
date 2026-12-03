# Progress log

## Status

| Phase | Description | Status |
|---|---|---|
| 0 | Repository scaffolding (tooling, CI, public-repo security) | done |
| 1 | Feature under test + versioned prompts | in progress — step 1/9 (settings) done |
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
- **2026-12-03** — Models verified on the official models overview: classifier
  `claude-haiku-5-5` (low cost), judge `claude-sonnet-5-5` (different, stronger model).
- **2026-12-03** — Structured outputs via the SDK's native `messages.parse(output_format=...)`
  instead of `instructor`: recent models reject the forced `tool_choice` that `instructor`
  uses by default, and it removes one dependency.
- **2026-12-03** — No `temperature` in prompt parameters: the current API rejects sampling
  parameters. Outputs are therefore non-deterministic, which is one more reason for a
  statistical test in Phase 3.
- **2026-12-03** — Public repository: gitleaks (pre-commit + CI, full history), Dependabot,
  GitHub secret scanning with push protection, MIT license, SECURITY.md, GitHub noreply
  e-mail for commits, fictional data only in the golden dataset.

## Open questions

- Shape of the v3 (deliberately degraded) prompt: to decide together in Phase 1 step 6.

## Next step

Phase 1 step 2: `schemas.py` (`Category`, `Classification`) and `PromptConfig` + YAML loader.
