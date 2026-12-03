# Runtime image for the `lrg` CLI. Secrets come from the environment at run time, never
# from the image: nothing sensitive is copied (see .dockerignore).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first, so editing prompts or docs does not invalidate this layer.
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install .

COPY prompts ./prompts
COPY data ./data
COPY tests/fixtures ./tests/fixtures

# Run as an unprivileged user; runs, reports and cache are mounted volumes.
RUN useradd --create-home --uid 10001 lrg \
    && mkdir -p runs reports .llm_cache \
    && chown -R lrg:lrg /app
USER lrg

ENTRYPOINT ["lrg"]
CMD ["--help"]
