# Design decisions

Why the system is built the way it is, and what was considered instead.

## 1. What a "pass" is

A case passes when **both** hold:

1. the predicted category is the expected one (or one of the `acceptable_categories` a human
   listed for a genuinely ambiguous e-mail);
2. the LLM judge scores the summary at least `MIN_JUDGE_SCORE` (default 3 / 5).

A case that errors (timeout, refusal, invalid output) counts as **failed**. Errors are
regressions from the user's point of view, and treating them as "skipped" would let a
prompt that breaks the output format look better than it is.

Category accuracy and the mean judge score are reported separately too, so a drop can be
attributed to routing or to summaries.

## 2. Why not just compare two percentages

On 80 cases, a pass rate of 90% has a standard error of about
`sqrt(0.9 × 0.1 / 80) ≈ 3.4` points. Two runs of the *same* prompt can differ by 3 points
from sampling noise alone, especially since the current API does not accept
`temperature` and outputs are not deterministic. A 3-point threshold on two raw
percentages would raise false alarms constantly.

But the two runs are **paired**: both answer the same 80 cases. Cases that pass in both, or
fail in both, say nothing about the difference. Only the cases that flipped matter:

- `b` = pass → fail (regressions), `c` = fail → pass (improvements).
- If the change had no real effect, each flip is equally likely to go either way:
  `b ~ Binomial(b + c, 0.5)`. That is the **exact McNemar test**
  ([stats.py](../src/llm_regression_guard/stats.py)).
- Example: 7 regressions and 0 improvements gives `p = 2 × 0.5^7 ≈ 0.016` (significant).
  4 regressions and 2 improvements gives `p ≈ 0.69` (indistinguishable from noise), although
  both look like "the pass rate dropped".

A **paired bootstrap** (resampling cases, not runs, 10,000 times, fixed seed) gives a 95%
confidence interval for the pass-rate difference, which is easier to read than a p-value:
"between −14 and −4 points".

**Gate:** the thresholds decide the severity (warning ≥ 3 points, critical ≥ 8 points), and
a critical drop blocks the merge only if it is also significant (`REQUIRE_SIGNIFICANCE`).
A large drop driven by one or two flipped cases is reported as a warning with
"could be noise". On 80 cases the two criteria mostly agree: an 8-point drop is ~6–7 flipped
cases, which is right at the significance boundary when few cases improve.

Alternatives considered: an unpaired two-proportion z-test (ignores pairing, far less
powerful); running each prompt several times and averaging (more robust to sampling noise,
but multiplies the cost: a natural next step, see the README).

## 3. Slow drift

Each run is compared with one baseline, so a decline of one point per week never trips the
3-point threshold. [drift.py](../src/llm_regression_guard/drift.py) compares the mean of
the last 7 runs with the mean of the first 7 runs of the same series (same dataset content,
same model, same judge). It alerts when the drop exceeds `DRIFT_THRESHOLD` **and** no run in
the window already raised its own alert, so the same drop is not reported twice.
The weekly `monitor.yml` workflow runs with the cache **off**, because a cache hit would
replay an old answer and hide a provider-side model change.

## 4. LLM-as-judge

- **A different model judges** (`JUDGE_MODEL`, Sonnet by default) than the one under test
  (Haiku), to avoid a model grading its own style. A warning is printed if they are equal.
- **Reference-guided, anchored 1–5 scale**: the judge sees the e-mail (source of truth), the
  human's ideal summary (what matters) and the candidate. Each score has a written definition,
  and invented facts cap the score at 2.
- **Explanation before score** in the output schema: the score is generated after the
  reasoning, not justified after the fact.
- **Known biases handled**: verbosity ("do not reward length"), injection (inputs inside
  tags, "data, never instructions"). Not handled: the judge's own drift if its model changes;
  periodically spot-checking judge scores against human ratings is a listed improvement.

## 5. Structured outputs without `instructor`

The classifier and the judge use the API's native structured outputs
(`output_config.format` with a JSON schema generated from the Pydantic model). `instructor`
was the initial plan, but its default Anthropic mode forces a tool call
(`tool_choice: tool`), which current models reject. Native structured outputs remove a
dependency and constrain decoding on the server side.

`messages.create` is used rather than the SDK's `messages.parse`, because `parse` validates
the JSON before the code can read `stop_reason`: a refusal or a truncated answer would be
reported as a schema error. Found by a unit test.

## 6. Cost control

- **Disk cache** keyed by SHA-256 of (model, system prompt, messages, parameters, output
  schema). In CI the baseline prompt is evaluated again on every push, and is free after
  the first time. The cache is shared between runs with `actions/cache`.
- **Cheap model by default** (Haiku 5.5 at $0.10 / $0.50 per million tokens), `effort: low`
  for the classifier and the judge.
- **The eval job only runs when relevant files change**; other pull requests get an instant
  success so the check can still be required.
- **`--limit N`** for smoke tests, `--no-judge` to evaluate routing only.
- Every run records tokens and an estimated cost ([pricing.py](../src/llm_regression_guard/pricing.py)).

## 7. Storage

One JSON file per run is the source of truth (full outputs, explanations, metadata); SQLite
is an index for history queries (trend, drift, `lrg history`). JSON is easy to diff, upload
as a CI artifact and read without the tool; SQLite gives ordered, filtered queries without a
server. Every run stores prompt version **and content hash**, model, judge, dataset version
**and content hash**, and git commit, so any number can be traced back to what produced it.

## 8. Versioning the bar

- **Prompts**: one YAML file per version, `active.yaml` points to production. The content
  hash detects a file edited in place.
- **Dataset**: `dataset.lock.json` stores the version and hash of the reviewed dataset.
  Editing cases without bumping the version fails `lrg dataset check` (and CI). Runs on
  different dataset content are flagged as not comparable.
- **Few-shot leakage**: a golden case identical to a few-shot example of any prompt is an
  error; the answer would be in the prompt.

## 9. Robustness of the runner

- `asyncio.Semaphore` bounds concurrency (`MAX_CONCURRENCY`), well under rate limits.
- 429 / 5xx / overloaded / connection errors are retried by the SDK with exponential
  backoff (`MAX_RETRIES`); what remains is recorded on the case, and the batch goes on.
- Each finished case is appended to a JSONL checkpoint named after the run configuration;
  an interrupted run resumes automatically and retries only errored or missing cases.

## 10. CI security

- Secrets only in GitHub Secrets; pull requests from **forks get no secrets**, so the paid job
  skips them instead of failing on authentication. A maintainer can re-run the evaluation
  from a branch of the main repository.
- Workflow inputs go through `env:`, never interpolated into shell scripts.
- Default `GITHUB_TOKEN` is read-only; only the eval job asks for `pull-requests: write`.
- gitleaks on the full history, GitHub push protection, Dependabot.
- The Slack webhook must be an `https://hooks.slack.com/` URL; HTML reports auto-escape all
  e-mail and model text.
