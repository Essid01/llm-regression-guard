# Progress log

## Status (2026-12-03)

| Phase | Description | Status |
|---|---|---|
| 0 | Repository scaffolding, tooling, CI, public-repo security | done |
| 1 | Feature under test (classifier) + versioned prompts v1/v2/v3 | done |
| 2 | Golden dataset: format, validator, version lock, coverage, writing guide | tooling done — **cases to be written by hand** |
| 3 | Evaluation engine: async runner, LLM judge, storage, comparison, McNemar + bootstrap | done |
| 4 | HTML report, Markdown summary, Slack alerts (dry-run), slow-drift detection | done |
| 5 | GitHub Actions: PR evaluation, sticky comment, merge blocking, weekly drift monitor | done — needs the API key secret |
| 6 | Docker, docker-compose, README, design doc, demo scenario | done — results table pending real runs |

114 tests pass offline (mocked LLM + simulator); ruff and mypy `--strict` clean.

## What remains (needs the project owner)

1. **Write the golden dataset** (`data/golden/dataset.json`, 60–100 cases) following
   `data/golden/README.md`, then `lrg dataset check` and `lrg dataset lock`.
2. **Add secrets**: `gh secret set ANTHROPIC_API_KEY` (and `SLACK_WEBHOOK_URL` for alerts).
3. **First real runs** (`lrg eval --prompt v1 --baseline none`, then v2 and v3), then fill the
   README results table from `lrg history`, and run the PR demo (docs/DEMO.md).

## Decisions

- **2026-12-03** — `src/` layout, hatchling, ruff, mypy `--strict`, pytest; `live` tests excluded
  from CI.
- **2026-12-03** — Models verified on the official models overview: classifier
  `claude-haiku-5-5`, judge `claude-sonnet-5-5`.
- **2026-12-03** — Native structured outputs instead of `instructor` (forced tool choice is
  rejected by current models); `messages.create` + own validation so `stop_reason` is checked
  before parsing (a unit test caught `messages.parse` misreporting refusals).
- **2026-12-03** — No `temperature` (rejected by the current API): outputs are non-deterministic,
  hence paired statistics.
- **2026-12-03** — Pass = correct category (or a human-listed acceptable one) AND judge ≥ 3;
  errors count as failures.
- **2026-12-03** — FAIL requires a critical drop that is also significant (exact McNemar,
  α = 0.05); otherwise it is downgraded to a warning.
- **2026-12-03** — Slow drift = mean of the last 7 runs vs the first 7 of the same series
  (dataset hash, model, judge), only when no run already alerted.
- **2026-12-03** — Offline simulator (keyword model) for demos and end-to-end tests; its runs
  are flagged `simulated` and excluded from history by default.
- **2026-12-03** — CI eval runs on every PR but skips instantly unless prompts, dataset or
  evaluation code changed, so `llm-eval` can be a required check.
- **2026-12-03** — Public repository: gitleaks, push protection, Dependabot, branch protection
  (`checks`, `secret-scan`, `llm-eval` required, admins can bypass), noreply commit e-mail.

## Next step

Write the golden dataset, then run the first real evaluations.
