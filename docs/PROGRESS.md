# Progress log

## Status (2026-12-27)

| Phase | Description | Status |
|---|---|---|
| 0 | Repository scaffolding, tooling, CI, public-repo security | done |
| 1 | Feature under test (classifier) + versioned prompts v1/v2/v3 | done |
| 2 | Golden dataset: format, validator, version lock, coverage, writing guide | done — 100 cases, version 1.0.0 |
| 3 | Evaluation engine: async runner, LLM judge, storage, comparison, McNemar + bootstrap | done |
| 4 | HTML report, Markdown summary, Slack alerts (dry-run), slow-drift detection | done |
| 5 | GitHub Actions: PR evaluation, sticky comment, merge blocking, weekly drift monitor | done — verified with a real run on PR #3 |
| 6 | Docker, docker-compose, README, design doc, demo scenario | done — README filled from real runs |

114 tests pass offline (mocked LLM + simulator); ruff and mypy `--strict` clean.

## Golden dataset 1.0.0 and official runs (2026-12-27)

- 100 cases (25 per category, 33 hard): the 80-case draft, one inconsistent case rewritten
  (`gen-012`), and 20 hard cases built around the tie-break rule.
- Labels cross-checked blind with v2 by `claude-sonnet-5-5` and `claude-opus-5-5`: one
  disagreement (`acc-010`), relabelled to billing (account acceptable).
- Official runs (Haiku classifier, Sonnet judge): v1 97.0%, v2 99.0% (PASS vs v1),
  v3 95.0% (WARNING vs v2, McNemar p = 0.125). Results are in the README.
- CI path verified on a throwaway PR (#3): real evaluation, sticky comment, report artifact.

## What could come next

1. Slack webhook secret (`SLACK_WEBHOOK_URL`) to see the alerts in a channel.
2. A gate on the mean judge score (v3 lost 0.5 points of summary quality without failing).
3. Several samples per case to separate model noise from real change.

## Pipeline validation on the draft dataset 0.1.0 (2026-12-27)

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

- **2026-12-27** — Dataset 1.0.0 is checked by a blind cross-check against two stronger models
  rather than by several human annotators; the README says so instead of claiming human
  verification.

## Next step

Optional improvements above; the project is complete as a portfolio piece.
