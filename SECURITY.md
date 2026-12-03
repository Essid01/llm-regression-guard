# Security Policy

## Reporting a vulnerability

Please **do not open a public issue** for security problems.
Use GitHub's private reporting instead: **Security → Report a vulnerability** on this
repository. You will get an answer within 7 days.

## How this project handles secrets and data

- **No secrets in the repository.** The Anthropic API key and the Slack webhook URL are read
  from environment variables (`.env` locally, GitHub Secrets in CI). `.env` is git-ignored;
  only `.env.example` (no values) is committed.
- **Secrets are never logged.** They are stored as `pydantic.SecretStr`, which masks them in
  `repr()`, logs and tracebacks.
- **Secret scanning runs on every push and pull request** (gitleaks in CI, and a pre-commit
  hook locally), in addition to GitHub secret scanning with push protection.
- **Pull requests from forks never receive secrets.** The standard CI job uses a mocked LLM and
  needs no secret; the paid evaluation job only runs with the repository's own secrets.
- **Workflows run with least privilege** (`permissions: contents: read` by default).
- **No real personal data.** The golden dataset is hand-written and fictional: invented names,
  `example.com` addresses, no real customer e-mails.
- **Dependencies** are monitored by Dependabot (Python packages and GitHub Actions).

## Supported versions

Only the latest commit on `main` is supported.
