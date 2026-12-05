"""Precision / recall / F1 per policy, with zero-division guards."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> Optional[float]:
        d = self.tp + self.fp
        return self.tp / d if d else None

    @property
    def recall(self) -> Optional[float]:
        d = self.tp + self.fn
        return self.tp / d if d else None

    @property
    def f1(self) -> Optional[float]:
        p, r = self.precision, self.recall
        if p is None or r is None or (p + r) == 0:
            return None
        return 2 * p * r / (p + r)


def score(pairs: Iterable[tuple[set[str], set[str]]], policy_ids: Iterable[str]) -> dict[str, Counts]:
    """pairs: (expected_policy_ids, predicted_policy_ids) per call."""
    out = {p: Counts() for p in policy_ids}
    for expected, predicted in pairs:
        for p, c in out.items():
            e, g = p in expected, p in predicted
            c.tp += e and g
            c.fp += (not e) and g
            c.fn += e and (not g)
    return out


def percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, max(0, round(q / 100 * (len(sorted_values) - 1))))
    return sorted_values[idx]
