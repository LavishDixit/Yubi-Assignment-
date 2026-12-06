import json
import re

import pytest

from src.data.synthetic import generate_calls
from src.detectors.classifier import (
    MAX_SENTENCE_WORDS, LayeredAuditor, SentenceClassifier, build_dataset, window_sentence,
)
from src.detectors.judge import build_prompt
from src.detectors.redact import redact
from src.detectors.rule_engine import RuleEngine, load_policies
from src.eval import eval_labeled
from src.pipeline.storage import AuditStore
from src.policies.models import Call, Severity, Verdict, Violation
from src.report import build_report

RULES = RuleEngine.from_yaml()
POLICIES = load_policies(RuleEngine.DEFAULT_RULES)
SEV = {p.id: p.severity for p in POLICIES}


# ------------------------------------------------------------------ windowing
def test_short_sentences_are_untouched():
    s = "apna otp batao"
    assert window_sentence(s) == [s]
    exactly = " ".join(["w"] * MAX_SENTENCE_WORDS)
    assert window_sentence(exactly) == [exactly]


def test_long_sentence_windows_cover_every_word_and_overlap():
    words = [f"w{i}" for i in range(57)]
    wins = window_sentence(" ".join(words))
    assert len(wins) > 1 and all(len(w.split()) <= 10 for w in wins)
    covered = {x for w in wins for x in w.split()}
    assert covered == set(words)  # nothing dropped, including the tail
    assert wins[0].split()[5:] == wins[1].split()[:5]  # overlap = stride


def test_window_disabled_with_large_limit():
    s = " ".join(["w"] * 80)
    assert window_sentence(s, max_words=10**9) == [s]


@pytest.fixture(scope="module")
def clf():
    return SentenceClassifier().fit(*build_dataset(generate_calls(2500, seed=71, hard_split="train")))


def strip(raw):
    r = dict(raw)
    r["turns"] = [{"speaker": t["speaker"], "text": re.sub(r"[.!?,।]", " ", t["text"]).lower()} for t in raw["turns"]]
    return r


def test_windowing_improves_recall_on_unpunctuated_asr_style_text(clf):
    raws = generate_calls(800, seed=72, hard_split="test")
    plain = LayeredAuditor(RULES, clf, SEV, max_sentence_words=10**9)
    windowed = LayeredAuditor(RULES, clf, SEV)
    crit = {"P02_CREDENTIAL_REQUEST", "P04_ABUSE_OR_THREAT", "P05_DNC_IGNORED"}

    def critical_recall(aud):
        hit = tot = 0
        for raw in raws:
            pred = aud.audit(Call.from_dict(strip(raw))).policy_ids
            for pid in raw["meta"]["tiers"]:
                if pid in crit:
                    tot += 1
                    hit += pid in pred
        return hit / tot

    assert critical_recall(windowed) > critical_recall(plain) + 0.03


def test_windowing_does_not_change_punctuated_verdicts(clf):
    calls = [Call.from_dict(r) for r in generate_calls(300, seed=73, hard_split="test")]
    a = LayeredAuditor(RULES, clf, SEV).audit_many(calls)
    b = LayeredAuditor(RULES, clf, SEV, max_sentence_words=10**9).audit_many(calls)
    assert [v.policy_ids for v in a] == [v.policy_ids for v in b]


def test_easy_critical_violations_survive_missing_punctuation(clf):
    aud = LayeredAuditor(RULES, clf, SEV)
    for raw in generate_calls(400, seed=74, hard_split="test"):
        pred = aud.audit(Call.from_dict(strip(raw))).policy_ids
        for pid, tier in raw["meta"]["tiers"].items():
            if pid in {"P02_CREDENTIAL_REQUEST", "P04_ABUSE_OR_THREAT"} and tier in {"easy", "obfuscated"}:
                assert pid in pred, (raw["call_id"], pid)


# ------------------------------------------------------------------- redaction
@pytest.mark.parametrize("raw,token", [
    ("my card is 4111 1111 1111 1111 ok", "[CARD]"),
    ("card 4111-1111-1111-1111", "[CARD]"),
    ("call me on 9876543210", "[PHONE]"),
    ("call me on +91 9876543210", "[PHONE]"),
    ("mail me at lavish.d+test@example.co.in", "[EMAIL]"),
    ("PAN is ABCDE1234F", "[PAN]"),
    ("aadhaar 1234 5678 9012", "[AADHAAR]"),
])
def test_pii_is_masked(raw, token):
    out = redact(raw)
    assert token in out and not re.search(r"\d{9,}", out) and "@example" not in out


@pytest.mark.parametrize("text", ["Your EMI of 5000 rupees is due on the 5th.", "scheme gives 12 percent in 3 years", "pin code 411001"])
def test_ordinary_numbers_are_not_masked(text):
    assert redact(text) == text


def test_llm_prompt_never_contains_raw_pii():
    call = Call.from_dict({"call_id": "p", "turns": [
        {"speaker": "customer", "text": "my number is 9876543210 and card 4111 1111 1111 1111"}]})
    prompt = build_prompt(call, {"P02_CREDENTIAL_REQUEST": "x"}, ["P02_CREDENTIAL_REQUEST"])
    assert "9876543210" not in prompt and "4111" not in prompt and "[PHONE]" in prompt and "[CARD]" in prompt


# ---------------------------------------------------------------------- report
def make_store():
    s = AuditStore()
    s.upsert([
        ("c1", "h1", Verdict("c1", "violation", (Violation("P02_CREDENTIAL_REQUEST", Severity.CRITICAL, "rules", 2, "apna otp batao"),))),
        ("c2", "h2", Verdict("c2", "clean")),
        ("c3", "h3", Verdict("c3", "needs_review", (), ("needs_review:P05_DNC_IGNORED",))),
    ])
    return s


def test_report_contains_summary_and_flagged_calls():
    html = build_report(make_store())
    assert html.startswith("<!doctype html>") and "3 calls audited" in html
    assert "P02_CREDENTIAL_REQUEST" in html and "c1" in html and "needs_review:P05_DNC_IGNORED" in html
    assert html.index("c1") < html.index("c3")  # most severe first


def test_report_escapes_untrusted_transcript_text():
    s = AuditStore()
    evil = '<script>alert(1)</script>"><img src=x onerror=alert(2)>'
    s.upsert([("<b>id</b>", "h", Verdict("<b>id</b>", "violation",
              (Violation("P02_CREDENTIAL_REQUEST", Severity.CRITICAL, "rules", 0, evil),)))])
    html = build_report(s)
    assert "<script>alert(1)" not in html and "<img src=x" not in html and "&lt;script&gt;" in html
    assert "<b>id</b>" not in html


def test_report_for_empty_store_does_not_crash():
    assert "0 calls audited" in build_report(AuditStore())


# ------------------------------------------------------------ labelled-file eval
def test_eval_labeled_on_sample_calls(capsys):
    from pathlib import Path
    sample = Path(__file__).resolve().parent.parent / "data" / "sample_calls.json"
    assert eval_labeled.main([str(sample), "--rules-only"]) == 0
    assert "exact-match calls: 8/8" in capsys.readouterr().out


def test_eval_labeled_reports_misses(tmp_path, capsys):
    f = tmp_path / "x.json"
    f.write_text(json.dumps([{"call_id": "m1", "call_hour": 12, "expected": ["P03_GUARANTEED_RETURNS"], "turns": [
        {"speaker": "agent", "text": "I am an AI assistant. This call is recorded. Please be careful."}]}]))
    eval_labeled.main([str(f), "--rules-only"])
    assert "m1: missed=['P03_GUARANTEED_RETURNS']" in capsys.readouterr().out
