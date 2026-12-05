import pytest

from src.data.synthetic import POLICIES, generate_calls
from src.detectors.rule_engine import RuleEngine
from src.eval.metrics import Counts, percentile, score
from src.policies.models import Call

ENGINE = RuleEngine.from_yaml()
CRITICAL = {"P02_CREDENTIAL_REQUEST", "P04_ABUSE_OR_THREAT", "P05_DNC_IGNORED"}


def test_generator_is_deterministic_per_seed():
    assert generate_calls(50, seed=7) == generate_calls(50, seed=7)
    assert generate_calls(50, seed=7) != generate_calls(50, seed=8)


def test_generator_labels_are_wellformed():
    for raw in generate_calls(300, seed=1):
        assert set(raw["expected"]) <= set(POLICIES)
        assert set(raw["meta"]["tiers"]) == set(raw["expected"])
        assert Call.from_dict(raw).is_auditable


def test_invariant_no_missed_easy_or_obfuscated_critical_violation():
    """Critical violations phrased the way the policy was designed must never be missed."""
    missed = []
    for raw in generate_calls(2000, seed=123):
        pred = ENGINE.audit(Call.from_dict(raw)).policy_ids
        for pid, tier in raw["meta"]["tiers"].items():
            if pid in CRITICAL and tier in {"easy", "obfuscated"} and pid not in pred:
                missed.append((raw["call_id"], pid, tier))
    assert not missed, missed[:5]


def test_invariant_no_false_positives_outside_known_hard_negative():
    """Only P01 may false-alarm (unusual disclosure wording); every other policy stays precise."""
    for raw in generate_calls(2000, seed=321):
        extra = ENGINE.audit(Call.from_dict(raw)).policy_ids - set(raw["expected"])
        assert extra <= {"P01_AI_DISCLOSURE"}, (raw["call_id"], extra)


def test_metrics_math():
    pairs = [({"A"}, {"A"}), ({"A"}, set()), (set(), {"A"}), (set(), set())]
    c = score(pairs, ["A"])["A"]
    assert (c.tp, c.fp, c.fn) == (1, 1, 1)
    assert c.precision == 0.5 and c.recall == 0.5 and c.f1 == 0.5


def test_metrics_zero_division_is_none_not_crash():
    c = Counts()
    assert c.precision is None and c.recall is None and c.f1 is None


def test_percentile_edges():
    assert percentile([], 99) == 0.0
    assert percentile([5.0], 50) == 5.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 100) == 4.0
