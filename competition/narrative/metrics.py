"""Standard-library scores for the eval sets: macro-F1 and percentile-bootstrap 95% intervals."""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence

BOOTSTRAP_RESAMPLES = 2000


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def macro_f1(gold: Sequence[str], pred: Sequence[str]) -> float:
    """Unweighted mean F1 over the labels present in ``gold``; a prediction outside them still costs precision."""
    scores = []
    for label in sorted(set(gold)):
        tp = sum(g == p == label for g, p in zip(gold, pred, strict=True))
        fp = sum(p == label != g for g, p in zip(gold, pred, strict=True))
        fn = sum(g == label != p for g, p in zip(gold, pred, strict=True))
        scores.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return mean(scores)


def bootstrap_ci(n: int, statistic: Callable[[list[int]], float], seed: int = 1234) -> list[float]:
    """95% percentile interval of ``statistic`` over item-index resamples (fixed seed, so reruns match)."""
    if not n:
        return [0.0, 0.0]
    rng = random.Random(seed)
    values = sorted(statistic([rng.randrange(n) for _ in range(n)]) for _ in range(BOOTSTRAP_RESAMPLES))
    return [round(values[int(0.025 * BOOTSTRAP_RESAMPLES)], 4), round(values[int(0.975 * BOOTSTRAP_RESAMPLES) - 1], 4)]


def stratified_bootstrap_ci(
    sizes: Sequence[int], statistic: Callable[[list[list[int]]], float], seed: int = 1234
) -> list[float]:
    """95% percentile interval of ``statistic`` when each group of ``sizes`` is resampled on its own (fixed seed)."""
    rng = random.Random(seed)
    values = sorted(
        statistic([[rng.randrange(n) for _ in range(n)] for n in sizes]) for _ in range(BOOTSTRAP_RESAMPLES)
    )
    return [round(values[int(0.025 * BOOTSTRAP_RESAMPLES)], 4), round(values[int(0.975 * BOOTSTRAP_RESAMPLES) - 1], 4)]
