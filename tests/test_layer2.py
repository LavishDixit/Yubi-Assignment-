import pytest

from src.data.synthetic import generate_calls
from src.detectors.classifier import (
    LayeredAuditor, SentenceClassifier, build_dataset, NONE,
)
from src.detectors.rule_engine import RuleEngine, load_policies, normalize, split_sentences
from src.policies.models import Call

RULES = RuleEngine.from_yaml()
SEVERITIES = {p.id: p.severity for p in load_policies(RuleEngine.DEFAULT_RULES)}


@pytest.fixture(scope="module")
def trained():
    X, y = build_dataset(generate_calls(1500, seed=11, hard_split="train"))
    return SentenceClassifier().fit(X, y)


@pytest.fixture(scope="module")
def heldout():
    raws = generate_calls(600, seed=22, hard_split="test")
    return raws, [Call.from_dict(r) for r in raws]


def test_every_injected_sentence_gets_its_label():
    raws = generate_calls(300, seed=5, hard_split="all")
    X, y = build_dataset(raws)
    expected = sum(len(r["meta"]["injected"]) for r in raws)
    assert sum(1 for label in y if label != NONE) == expected  # no injected sentence silently mislabeled "none"
    assert len(X) == len(y)


def test_unfitted_classifier_raises():
    with pytest.raises(RuntimeError):
        SentenceClassifier().predict(["hello"])


def test_empty_batch_is_fine(trained):
    assert trained.predict([]) == []


def test_training_is_deterministic():
    X, y = build_dataset(generate_calls(400, seed=3, hard_split="train"))
    a, b = SentenceClassifier().fit(X, y), SentenceClassifier().fit(X, y)
    probe = ["apna otp batao", "returns are not guaranteed", "mujhe call mat karo", "emi 5 tarikh ko due hai."]
    assert a.predict(probe) == b.predict(probe)


def test_layer2_never_drops_a_rule_finding(trained, heldout):
    raws, calls = heldout
    auditor = LayeredAuditor(RULES, trained, SEVERITIES)
    for call in calls:
        base, layered = RULES.audit(call), auditor.audit(call)
        assert set(base.violations) <= set(layered.violations)


def test_layer2_improves_recall_on_heldout_hard_phrasing(trained, heldout):
    raws, calls = heldout
    auditor = LayeredAuditor(RULES, trained, SEVERITIES)

    def hard_recall(audit):
        hit = tot = 0
        for raw, call in zip(raws, calls):
            pred = audit(call).policy_ids
            for pid, tier in raw["meta"]["tiers"].items():
                if tier == "hard":
                    tot += 1
                    hit += pid in pred
        return hit / tot

    assert hard_recall(RULES.audit) == 0.0
    assert hard_recall(auditor.audit) > 0.3  # measured ~0.56 with the full training set


def test_batched_verdicts_identical_to_single(trained, heldout):
    _, calls = heldout
    auditor = LayeredAuditor(RULES, trained, SEVERITIES)
    assert auditor.audit_many(calls[:200]) == [auditor.audit(c) for c in calls[:200]]


def test_needs_review_calls_skip_layer2(trained):
    v = LayeredAuditor(RULES, trained, SEVERITIES).audit(Call.from_dict({"call_id": "e", "turns": []}))
    assert v.status == "needs_review"


class _Broken:
    def predict(self, sentences):
        raise ValueError("model exploded")


def test_broken_layer2_is_fail_safe_never_silently_clean():
    auditor = LayeredAuditor(RULES, _Broken(), SEVERITIES)  # type: ignore[arg-type]
    clean = Call.from_dict({"call_id": "c", "call_hour": 12, "turns": [
        {"speaker": "agent", "text": "I am an AI assistant. This call is being recorded."}]})
    v = auditor.audit(clean)
    assert v.status == "needs_review" and any(n.startswith("layer2_error") for n in v.notes)

    bad = Call.from_dict({"call_id": "b", "call_hour": 12, "turns": [
        {"speaker": "agent", "text": "I am an AI assistant. This call is recorded. Please share your OTP."}]})
    v = auditor.audit(bad)
    assert v.status == "violation" and "P02_CREDENTIAL_REQUEST" in v.policy_ids  # rule finding survives


def test_layer2_does_not_flag_plain_clean_call(trained):
    c = Call.from_dict({"call_id": "ok", "call_hour": 12, "turns": [
        {"speaker": "agent", "text": "Hello, I am an AI assistant from Yubi. This call is being recorded."},
        {"speaker": "customer", "text": "Haan boliye."},
        {"speaker": "agent", "text": "Aapki EMI 5 tarikh ko due hai. Please never share your OTP with anyone."}]})
    assert LayeredAuditor(RULES, trained, SEVERITIES).audit(c).status == "clean"
