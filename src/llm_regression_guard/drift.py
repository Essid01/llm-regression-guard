"""Slow-drift detection: a decline no single run-to-run comparison flags.

Each run is compared with the previous one, so a prompt (or a provider-side model update)
that loses one point per week never crosses the 3-point warning threshold, yet loses
seven points in seven weeks. A rolling mean over the last N runs, compared with the level
the series started from, catches that.
"""

import statistics
from dataclasses import dataclass


@dataclass(frozen=True)
class RunPoint:
    run_id: str
    pass_rate: float
    status: str | None  # pass / warning / fail from its own comparison, None if not compared


@dataclass(frozen=True)
class DriftResult:
    window: int
    reference: float | None  # mean pass rate of the first `window` runs
    rolling_mean: float | None  # mean pass rate of the last `window` runs
    alert: bool
    reason: str

    @property
    def drop(self) -> float | None:
        if self.reference is None or self.rolling_mean is None:
            return None
        return self.reference - self.rolling_mean


def rolling_means(values: list[float], window: int) -> list[float | None]:
    """Trailing mean at each position; None until a full window is available."""
    return [
        statistics.fmean(values[i + 1 - window : i + 1]) if i + 1 >= window else None
        for i in range(len(values))
    ]


def detect_drift(points: list[RunPoint], window: int, threshold: float) -> DriftResult:
    """``points`` oldest first, all on the same dataset version and model.

    Alert when the latest rolling mean is ``threshold`` below the reference level AND no run
    in the latest window raised its own alert: otherwise the drop is already reported.
    """
    if len(points) <= window:
        return DriftResult(window, None, None, False, f"need more than {window} runs")
    reference = statistics.fmean(p.pass_rate for p in points[:window])
    recent = points[-window:]
    current = statistics.fmean(p.pass_rate for p in recent)
    drop = reference - current
    already_alerted = [p.run_id for p in recent if p.status in ("warning", "fail")]
    if drop < threshold:
        return DriftResult(window, reference, current, False, f"rolling mean down {drop:.1%}")
    if already_alerted:
        return DriftResult(
            window, reference, current, False,
            f"rolling mean down {drop:.1%}, already reported by {len(already_alerted)} run(s)",
        )  # fmt: skip
    return DriftResult(
        window, reference, current, True,
        f"slow drift: {window}-run mean {current:.1%} vs {reference:.1%} at the start "
        f"(-{drop:.1%}) while no single run raised an alert",
    )  # fmt: skip
