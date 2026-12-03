"""Run persistence: full raw record as JSON, queryable history in SQLite."""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from llm_regression_guard.results import RunRecord

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id           TEXT PRIMARY KEY,
    created_at       TEXT NOT NULL,
    label            TEXT NOT NULL,
    prompt_version   TEXT NOT NULL,
    prompt_hash      TEXT NOT NULL,
    model            TEXT NOT NULL,
    judge_model      TEXT,
    dataset_version  TEXT NOT NULL,
    dataset_hash     TEXT NOT NULL,
    git_sha          TEXT,
    simulated        INTEGER NOT NULL,
    n_cases          INTEGER NOT NULL,
    pass_rate        REAL NOT NULL,
    accuracy         REAL NOT NULL,
    mean_judge_score REAL,
    n_errors         INTEGER NOT NULL,
    cost_usd         REAL,
    status           TEXT,
    json_path        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runs_created ON runs(created_at);
CREATE TABLE IF NOT EXISTS case_results (
    run_id             TEXT NOT NULL REFERENCES runs(run_id),
    case_id            TEXT NOT NULL,
    expected_category  TEXT NOT NULL,
    predicted_category TEXT,
    category_correct   INTEGER NOT NULL,
    judge_score        INTEGER,
    passed             INTEGER NOT NULL,
    latency_s          REAL,
    error              TEXT,
    PRIMARY KEY (run_id, case_id)
);
"""


class RunStore:
    """One JSON file per run (source of truth) + a SQLite index for history queries."""

    def __init__(self, runs_dir: Path) -> None:
        self.runs_dir = runs_dir
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = runs_dir / "history.sqlite"
        with self._connect() as db:
            db.executescript(_SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.db_path)
        db.row_factory = sqlite3.Row
        try:
            with db:  # commits on success, rolls back on error
                yield db
        finally:
            db.close()

    def json_path(self, run_id: str) -> Path:
        return self.runs_dir / f"{run_id}.json"

    def save(self, run: RunRecord, status: str | None = None) -> Path:
        m, s = run.metadata, run.summary
        path = self.json_path(m.run_id)
        path.write_text(run.model_dump_json(indent=2), encoding="utf-8")
        with self._connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO runs VALUES "
                "(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    m.run_id, m.created_at.isoformat(), m.label, m.prompt_version,
                    m.prompt_hash, m.model, m.judge_model, m.dataset_version, m.dataset_hash,
                    m.git_sha, int(m.simulated), s.n_cases, s.pass_rate, s.accuracy,
                    s.mean_judge_score, s.n_errors, s.cost_usd, status, str(path),
                ),
            )  # fmt: skip
            db.execute("DELETE FROM case_results WHERE run_id = ?", (m.run_id,))
            db.executemany(
                "INSERT INTO case_results VALUES (?,?,?,?,?,?,?,?,?)",
                [
                    (
                        m.run_id, r.case_id, r.expected_category.value,
                        r.predicted_category.value if r.predicted_category else None,
                        int(r.category_correct), r.judge_score, int(r.passed), r.latency_s,
                        r.error,
                    )
                    for r in run.results
                ],
            )  # fmt: skip
        return path

    def set_status(self, run_id: str, status: str) -> None:
        with self._connect() as db:
            db.execute("UPDATE runs SET status = ? WHERE run_id = ?", (status, run_id))

    def load(self, run_id: str) -> RunRecord:
        path = self.json_path(run_id)
        if not path.is_file():
            raise FileNotFoundError(f"no run {run_id!r} in {self.runs_dir}")
        return RunRecord.model_validate_json(path.read_text(encoding="utf-8"))

    def history(
        self,
        *,
        limit: int = 50,
        prompt_version: str | None = None,
        dataset_hash: str | None = None,
        model: str | None = None,
        judge_model: str | bool | None = False,
        include_simulated: bool = False,
    ) -> list[sqlite3.Row]:
        """Most recent runs first, optionally filtered.

        ``judge_model=False`` (default) does not filter; ``None`` keeps runs without a judge.
        """
        where: list[str] = ["1=1"]
        params: list[str] = []
        if judge_model is None:
            where.append("judge_model IS NULL")
        elif isinstance(judge_model, str):
            where.append("judge_model = ?")
            params.append(judge_model)
        for column, value in (
            ("prompt_version", prompt_version),
            ("dataset_hash", dataset_hash),
            ("model", model),
        ):
            if value is not None:
                where.append(f"{column} = ?")
                params.append(value)
        if not include_simulated:
            where.append("simulated = 0")
        query = (
            f"SELECT * FROM runs WHERE {' AND '.join(where)} "
            "ORDER BY created_at DESC, run_id DESC LIMIT ?"
        )
        with self._connect() as db:
            return list(db.execute(query, (*params, limit)))

    def latest(
        self,
        *,
        prompt_version: str | None = None,
        dataset_hash: str | None = None,
        model: str | None = None,
        include_simulated: bool = False,
    ) -> RunRecord | None:
        rows = self.history(
            limit=1,
            prompt_version=prompt_version,
            dataset_hash=dataset_hash,
            model=model,
            include_simulated=include_simulated,
        )
        return self.load(rows[0]["run_id"]) if rows else None
