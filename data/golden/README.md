# Golden dataset

`dataset.json` is the bar every prompt or model change is measured against. It is
**curated and checked before every locked version**: a test set nobody checked tends to
contain the cases a model already finds easy, and wrong expected answers. Version 1.0.0 adds
20 hard cases built around the tie-break rule (the action asked wins over the background
story) and was cross-checked blind against two stronger models; each disagreement is
resolved and noted in the case's `notes`.

## Format

```json
{
  "version": "1.0.0",
  "created_at": "2026-12-10",
  "description": "What changed in this version and why.",
  "cases": [
    {
      "id": "billing-001",
      "email": "Hi, I was charged twice for invoice INV-1042. Please refund the duplicate.",
      "expected_category": "billing",
      "acceptable_categories": [],
      "ideal_summary": "The customer asks for a refund of a duplicate charge on invoice INV-1042.",
      "expected_difficulty": "easy",
      "language": "en",
      "tags": [],
      "notes": "Canonical billing case: explicit refund request with an invoice number."
    }
  ]
}
```

| Field | Rule |
|---|---|
| `id` | Stable forever (comparisons between runs are made case by case on this id). Lower-case, e.g. `billing-007`, `ambig-003`. Never reuse a deleted id. |
| `email` | Fictional text only: invented names, `example.com` addresses, fake invoice numbers. No real customer data. |
| `expected_category` | `billing`, `technical`, `account` or `general`. |
| `acceptable_categories` | Only for genuinely ambiguous e-mails: other categories a careful human would also accept. Requires the `ambiguous` tag. Keep it rare, otherwise the bar gets too easy. |
| `ideal_summary` | One English sentence with the key specifics (amounts, error names, product area). The LLM judge compares the model's summary against it. |
| `expected_difficulty` | `easy`, `medium` or `hard`, as you judge it before seeing any model output. |
| `language` | `en`, `fr` or `mixed` (`mixed` requires the `mixed_language` tag). |
| `tags` | From a fixed vocabulary: `ambiguous`, `short`, `long`, `typos`, `sarcastic`, `mixed_language`, `angry`, `multi_issue`, `injection`. |
| `notes` | Why this case matters: which failure it is meant to catch. |

Category definitions are the ones in `prompts/classifier/v2.yaml`.

## Coverage targets

`lrg dataset check` reports these and warns when one is not met (`--strict` makes them errors):

- 60 to 100 cases, at least 12 per category, at least 10 `hard` cases;
- at least 25% English and 25% French, at least 3 mixed-language e-mails;
- at least 8 `ambiguous`, 5 `short`, 5 `typos`, 4 `sarcastic` cases.

The check also fails if a case copies a few-shot example from any prompt (test leakage).

## Changing the dataset

A change to the cases moves the bar: runs on different dataset versions are not comparable.

1. Edit `dataset.json` and bump `version` (patch: fix a typo; minor: add cases; major: change
   expected answers or remove cases).
2. `lrg dataset check` must pass.
3. `lrg dataset lock` records the new version and hash in `dataset.lock.json`.
4. Commit both files together.

CI runs `lrg dataset check`: editing cases without bumping the version fails the build.
