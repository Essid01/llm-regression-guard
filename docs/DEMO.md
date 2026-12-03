# Demo scenario

Two variants: **offline** (no API key, 1 minute, shows the mechanics with a keyword simulator)
and **real** (API key + Slack webhook, the end-to-end story).

## A. Offline, in one command

```bash
make demo                 # or: docker compose run --rm demo
```

It evaluates the degraded prompt `v3` against `v2` on the small test fixture with the
offline simulator, prints the comparison, writes `reports/demo/latest.html` and prints the
Slack message it would send (`--dry-run`). Numbers are labelled SIMULATED everywhere.

## B. Real: a prompt change is caught before it ships

Prerequisites: `ANTHROPIC_API_KEY` and `SLACK_WEBHOOK_URL` set as repository secrets
(`gh secret set ANTHROPIC_API_KEY`, `gh secret set SLACK_WEBHOOK_URL`), the golden dataset
written and locked, branch protection requiring the `llm-eval` check (already configured).

1. **Baseline locally** (fills the cache, records history):
   ```bash
   lrg eval --prompt v2 --baseline none
   lrg eval --prompt v1 --baseline v2        # how much v2 improved on v1
   ```
2. **Open a pull request that ships the degraded prompt**:
   ```bash
   git switch -c demo/degraded-prompt
   sed -i 's/^active: v2/active: v3/' prompts/classifier/active.yaml
   git commit -am "feat: raccourcit le prompt de classification"
   git push -u origin demo/degraded-prompt
   gh pr create --fill
   ```
3. **Watch the `llm-eval` check**: it evaluates `v3` against `v2` as it is on `main`.
   - the PR gets a comment with the status, the pass-rate change, McNemar's p-value, the
     confidence interval and the list of regressed cases;
   - Slack receives the alert with the key figures;
   - the HTML report (side-by-side outputs of each regressed case) is attached to the run as
     the `llm-eval-report` artifact;
   - on a critical, significant regression the check fails and **the merge button is blocked**.
4. **Close the PR** without merging. Re-run with a fix (`active: v2`) to see the check pass.

## C. Slow drift

`monitor.yml` runs every Monday (or `gh workflow run monitor.yml`) with the cache off and
keeps its history between runs. After 8+ weekly runs, a gradual decline that never tripped
the per-run threshold raises a `SLOW DRIFT` alert.
