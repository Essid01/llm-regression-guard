# LLM Regression Guard

[![CI](https://github.com/Essid01/llm-regression-guard/actions/workflows/ci.yml/badge.svg)](https://github.com/Essid01/llm-regression-guard/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**CI/CD for LLM behaviour.** Every prompt or model change is evaluated against a
curated golden dataset. Regressions are detected case by case and tested for
statistical significance. The team is alerted on Slack and in the pull request, and a
critical regression blocks the merge. A weekly job catches slow drift that per-run checks miss.

![HTML report of the degraded prompt v3 against v2: warning, 4 regressed cases shown side by side](docs/img/report-v3.png)

<sub>Real report produced by `lrg eval --prompt v3 --baseline v2` (100 cases).</sub>

## Measured results

Real runs on 2026-12-27: classifier `claude-haiku-5-5`, judge `claude-sonnet-5-5`, golden
dataset 1.0.0 (100 cases, one sample per case). Reproduce with `lrg eval` and `lrg history`.

| Prompt | Pass rate | Category accuracy | Judge (1–5) | Cost / run | vs previous |
|---|---|---|---|---|---|
| v1 (baseline) | 97.0% | 98.0% | 4.93 | $0.26 | – |
| v2 (improved) | 99.0% | 99.0% | 4.99 | $0.27 | +2.0 pts, 2 fixed, 0 broken (McNemar p = 0.50) |
| v3 (deliberately degraded) | 95.0% | 95.0% | 4.46 | $0.26 | **WARNING**: −4.0 pts, 4 regressions (p = 0.13, 95% CI [−8, −1] pts) |

What the numbers say:

- **The degraded prompt is caught, but not blocked.** v3 moves subscription changes to `account`,
  and 3 of the 4 broken cases are exactly that (`bil-013`, `bil-019`, `hard-003`: cancellations
  and a downgrade); the fourth is a password reset sent to `technical`. The drop is above the warning threshold but not statistically
  significant on 100 cases, so the gate warns instead of failing. That is the intended
  behaviour: a strong model degrades gracefully, and blocking on noise would train people to
  ignore the check.
- **Summary quality fell more than the pass rate shows.** v3's 8-word summaries drop the
  judge score from 4.99 to 4.46, yet almost all stay above the pass bar (≥ 3). A per-metric
  threshold on the mean judge score is the obvious next gate.
- **Non-determinism is real.** The same v3 prompt on an earlier draft scored 96.2% locally and
  93.8% in CI. That is why changes are tested with paired statistics, not with a raw delta.
- **Cross-checking the labels**: two stronger models (`claude-sonnet-5-5`, `claude-opus-5-5`)
  classified all 100 cases blind with v2. They agreed with every label but one, which was
  relabelled (`acc-010`).

## How it works

```
 PR touches prompts/ or data/golden/
            │
            ▼
 ┌──────────────────────┐    ┌──────────────────────┐
 │ candidate prompt     │    │ baseline = prompt     │
 │ (PR branch)          │    │ as it is on main      │
 └──────────┬───────────┘    └──────────┬───────────┘
            ▼                           ▼
   async batch runner: classify each golden case (Haiku) ─► LLM judge scores summary (Sonnet)
            │            bounded concurrency · retries · resume · disk cache
            ▼
   per-case pass/fail ─► compare: Δ pass rate, Δ per category, regressions, improvements
                          McNemar exact test + paired bootstrap CI
            │
            ▼
   status pass / warning / fail ─► PR comment · Slack · HTML report · exit code blocks merge
```

The feature under test is a support e-mail classifier: it returns a category
(`billing`, `technical`, `account`, `general`) and a one-sentence English summary, using
the API's structured outputs. Prompts are versioned YAML files in
[prompts/classifier](prompts/classifier): `v1` baseline, `v2` improved, `v3` a deliberately
degraded "shorter prompt" refactor used to prove the guard works.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]" && pre-commit install
make check          # lint + mypy --strict + 100+ tests, no API key needed
make demo           # offline end-to-end demo (simulator): v2 -> v3, report + dry-run alert
```

With an API key (`cp .env.example .env`, then fill `ANTHROPIC_API_KEY`):

```bash
lrg eval --prompt v2 --baseline none          # first real run
lrg eval --prompt v3 --baseline v2 --dry-run  # compare, print the Slack alert instead of sending
lrg compare v1 v2                             # compare stored runs (make compare A=v1 B=v2)
lrg report latest                             # rebuild reports/latest.html
lrg history                                   # all runs, with status
```

`lrg eval` exits with code 1 on a critical regression (`--fail-on critical|warning|never`).

Docker: `docker compose run --rm demo` (offline) or
`docker compose run --rm lrg eval --prompt v2` (reads `.env`).

## Adding cases to the golden dataset

Every label is checked before a version is locked (blind cross-check against two stronger
models, each disagreement resolved and noted in the case). The format, rules and coverage
targets are in [data/golden/README.md](data/golden/README.md). In short: edit
`data/golden/dataset.json`, bump its `version`, run `lrg dataset check` (format, duplicates,
few-shot leakage, coverage), then `lrg dataset lock`. CI rejects edited cases without a
version bump, because a changed dataset moves the bar and old runs stop being comparable.

## Tuning the thresholds

All settings are environment variables (`.env` locally, repository *variables* in CI):

| Variable | Default | Meaning |
|---|---|---|
| `WARN_THRESHOLD` | `0.03` | pass-rate drop (absolute) that raises a warning |
| `CRITICAL_THRESHOLD` | `0.08` | drop that fails the check |
| `REQUIRE_SIGNIFICANCE` | `true` | a critical drop blocks only if McNemar p < `SIGNIFICANCE_LEVEL` |
| `MIN_JUDGE_SCORE` | `3` | minimum summary score (1–5) for a case to pass |
| `DRIFT_WINDOW` / `DRIFT_THRESHOLD` | `7` / `0.03` | rolling window and drop for slow-drift alerts |
| `LLM_MODEL` / `JUDGE_MODEL` | `claude-haiku-5-5` / `claude-sonnet-5-5` | model under test / judge |
| `LLM_CACHE_ENABLED` | `true` | replay identical calls from `.llm_cache/` |

Lower thresholds catch smaller regressions but, on ~80 cases, approach the noise level
(one case = 1.25 points). See [docs/DESIGN.md](docs/DESIGN.md#2-why-not-just-compare-two-percentages).

## Architecture decisions

Full rationale in [docs/DESIGN.md](docs/DESIGN.md). Highlights:

- **Paired statistics, not two percentages**: both runs answer the same cases, so only flipped
  cases carry information (exact McNemar test, paired bootstrap CI).
- **Pass = right category AND judge score ≥ 3**; errors count as failures.
- **Judge independence**: a different, stronger model grades summaries against a human
  reference with an anchored scale; explanation is generated before the score.
- **Provider abstraction**: the pipeline depends on an `LLMClient` protocol; the Anthropic
  client, the cache, the test fake and the offline simulator all implement it.
- **Native structured outputs** instead of `instructor` (whose forced tool call current models
  reject); `stop_reason` is checked before validation so refusals are not misreported.
- **Traceability**: every run stores prompt/dataset versions *and* content hashes, models and
  git commit, as JSON (source of truth) plus a SQLite index (history, trend, drift).
- **Cost**: disk cache shared across CI runs, cheap model and low effort by default, eval only
  when relevant files change.

## CI/CD

| Workflow | When | What |
|---|---|---|
| [ci.yml](.github/workflows/ci.yml) | every push / PR | gitleaks, ruff, mypy, tests (mocked LLM), dataset check, offline demo, Docker build |
| [eval.yml](.github/workflows/eval.yml) | PRs touching prompts / dataset / eval code | real evaluation vs `main`, sticky PR comment, Slack, report artifact, **fails on critical regression** |
| [monitor.yml](.github/workflows/monitor.yml) | weekly | production prompt, cache off, history kept between runs, slow-drift alert |

`main` is protected: the `llm-eval` check is required. Secrets (`ANTHROPIC_API_KEY`,
`SLACK_WEBHOOK_URL`) live in GitHub Secrets. **Known limitation:** pull requests from forks do
not receive secrets, so the evaluation is skipped for them (with a notice); a maintainer
re-runs it from a branch of this repository.

## Project layout

```
prompts/classifier/   v1.yaml v2.yaml v3.yaml active.yaml   versioned prompts
data/golden/          dataset.json (100 cases) + lock + writing guide
src/llm_regression_guard/
  classifier.py  judge.py           feature under test, LLM-as-judge
  llm/           base.py anthropic_client.py cache.py fake.py simulated.py
  runner.py      results.py         async batch evaluation, metrics
  compare.py     stats.py drift.py  comparison, McNemar, bootstrap, slow drift
  storage.py     report.py alerts.py  SQLite+JSON, HTML/Markdown, Slack
  cli.py         pipeline.py        `lrg` command
tests/                              unit + end-to-end tests, no network
docs/                               DESIGN.md, DEMO.md, PROGRESS.md
```

## Known limitations and next steps

- **One sample per case**: outputs are non-deterministic and each case is answered once.
  Running each case k times and testing on the per-case pass frequency would separate model
  noise from real change, at k× the cost.
- **Judge reliability is assumed, not measured**: next step is to hand-rate ~30 summaries and
  report the judge's agreement (Cohen's κ) with a human, and pin the judge model version.
- **Small dataset**: 100 cases can only detect drops of roughly 6+ points reliably (v3's 4-point
  drop was not significant); more cases or several samples per case would detect smaller ones.
- **Labels are model-cross-checked, not annotated by several people**: an inter-annotator
  agreement study (two people labelling independently, Cohen's κ) would make the bar firmer.
- **Reports are CI artifacts**, not a hosted page; publishing them (GitHub Pages) would make the
  Slack link clickable (`REPORT_BASE_URL`).
- **History in CI** lives in the Actions cache (evicted after 7 days without use, 10 GB limit);
  a real deployment would use a small database or object storage.
- **Single task**: the same pipeline could evaluate a text-to-SQL feature (execution accuracy
  against reference queries), the planned next integration.

## Security

No secret is ever committed: keys come from environment variables or GitHub Secrets, gitleaks
scans every commit (locally and in CI), and the golden dataset contains only fictional data.
See [SECURITY.md](SECURITY.md).

## License

[MIT](LICENSE)
