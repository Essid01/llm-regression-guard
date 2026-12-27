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

1. **Review the draft golden dataset** (`data/golden/dataset.json`, version 0.1.0, 80 cases,
   20 per category): check every expected category, acceptable category and ideal summary,
   fix or replace cases, add harder ones, then bump to 1.0.0 and `lrg dataset lock`.
2. **Add secrets**: `gh secret set ANTHROPIC_API_KEY` (and `SLACK_WEBHOOK_URL` for alerts).
3. **Official runs on the reviewed dataset** (v1, v2, v3), then fill the README results table
   from `lrg history`, and run the PR demo (docs/DEMO.md).

## Pipeline validation on the draft dataset (2026-12-27)

These runs check the real API path end to end. They do not go in the README, because the
dataset has not been reviewed yet.

| Run | Pass | Judge | Cost | Comparison |
|---|---|---|---|---|
| v1 | 98.8% | 4.91 | $0.21 | — |
| v2 | 100.0% | 5.00 | $0.21 | — |
| v3 vs v2 | 96.2% | 4.50 | $0.21 | WARNING: −3.7 pts, McNemar p = 0.25, 3 regressions (subscription → account) |

Takeaway: the draft is too easy for `claude-haiku-5-5` (v2 scores 100%), so the review must
add harder, more ambiguous cases. Otherwise a regression cannot reach significance on 80 cases.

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

- **2026-12-27** — First golden dataset is a draft (0.1.0), clearly labelled as pending human
  review; "human-verified" is only claimed after that review.

## Next step

Review the draft dataset case by case, then run the official evaluations.
