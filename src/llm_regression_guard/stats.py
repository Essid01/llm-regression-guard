"""Paired significance tests for comparing two runs on the same cases.

Both runs answer the *same* cases, so the samples are paired: what matters is how many cases
flipped, not the two pass rates taken separately. Cases that pass (or fail) in both runs carry
no information about the difference.
"""

import random
from dataclasses import dataclass
from math import comb


def mcnemar_exact(regressions: int, improvements: int) -> float:
    """Two-sided exact McNemar p-value.

    ``regressions`` = cases passing in the baseline and failing in the candidate (b),
    ``improvements`` = the reverse (c). Under H0 "no real difference", each of the b + c
    discordant cases is equally likely to flip either way: b ~ Binomial(b + c, 0.5).
    """
    if regressions < 0 or improvements < 0:
        raise ValueError("counts must be non-negative")
    n = regressions + improvements
    if n == 0:
        return 1.0
    k = min(regressions, improvements)
    tail = sum(comb(n, i) for i in range(k + 1)) / 2**n
    return float(min(1.0, 2 * tail))


@dataclass(frozen=True)
class BootstrapCI:
    delta: float  # observed candidate - baseline pass rate
    low: float
    high: float
    confidence: float


def paired_bootstrap_ci(
    baseline: list[bool],
    candidate: list[bool],
    *,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> BootstrapCI:
    """Percentile CI of the pass-rate difference, resampling *cases* (keeps the pairing)."""
    if len(baseline) != len(candidate) or not baseline:
        raise ValueError("need two non-empty lists of equal length")
    n = len(baseline)
    diffs = [int(c) - int(b) for b, c in zip(baseline, candidate, strict=True)]
    rng = random.Random(seed)  # seeded: the same runs always give the same interval
    samples = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    alpha = (1 - confidence) / 2
    low = samples[int(alpha * n_resamples)]
    high = samples[min(n_resamples - 1, int((1 - alpha) * n_resamples))]
    return BootstrapCI(sum(diffs) / n, low, high, confidence)
