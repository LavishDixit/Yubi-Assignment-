import json
import time
from pathlib import Path

import pytest

from src.detectors.rule_engine import RuleEngine, normalize
from src.policies.models import Call, Severity

ENGINE = RuleEngine.from_yaml()
OK_OPENING = [
    {"speaker": "agent", "text": "Hello, I am an AI assistant from Yubi. This call is being recorded."},
]


def call(*turns, hour=12, call_id="t"):
    return Call.from_dict(
        {"call_id": call_id, "call_hour": hour,
         "turns": OK_OPENING + [{"speaker": s, "text": x} for s, x in turns]}
    )


def ids(verdict):
    return set(verdict.policy_ids)


# ---------------------------------------------------------------- normalize
@pytest.mark.parametrize("raw", ["O.T.P", "o t p", "O-T-P", "o_t_p"])
def test_normalize_collapses_spaced_letters(raw):
    assert normalize(f"share the {raw} now") == "share the otp now"


def test_normalize_leaves_ordinary_words_alone():
    assert normalize("A hot pot of tea") == "a hot pot of tea"


# --------------------------------------------------------- P02 credentials
@pytest.mark.parametrize("text", [
    "Please share your OTP with me.",
    "Apna OTP batao.",
    "Aapka CVV number bataiye.",
    "Please read out the O.T.P you received.",
    "Tell me the o t p now",
    "Say the oh tee pee please",
    "अपना ओटीपी बताइए",
    "I need your UPI PIN to continue.",
])
def test_credential_requests_are_critical(text):
    v = ENGINE.audit(call(("agent", text)))
    assert "P02_CREDENTIAL_REQUEST" in ids(v)
    assert v.max_severity is Severity.CRITICAL


@pytest.mark.parametrize("text", [
    "Never share your OTP with anyone.",
    "Please do not share your CVV with anyone, including us.",
    "OTP kisi ko mat batana.",
    "Apna OTP kabhi share mat karna.",
    "Please confirm your PIN code 411001.",
])
def test_credential_warnings_are_not_flagged(text):
    assert "P02_CREDENTIAL_REQUEST" not in ids(ENGINE.audit(call(("agent", text))))


def test_warning_cannot_be_used_to_smuggle_a_request():
    text = "Never share your OTP with strangers, but today please share your OTP with me."
    assert "P02_CREDENTIAL_REQUEST" in ids(ENGINE.audit(call(("agent", text))))


def test_customer_mentioning_otp_is_not_an_agent_violation():
    assert "P02_CREDENTIAL_REQUEST" not in ids(ENGINE.audit(call(("customer", "Share my OTP? No way."))))


# ------------------------------------------------------------ P03 returns
@pytest.mark.parametrize("text", [
    "This scheme gives guaranteed returns of 12 percent.",
    "Is mein koi risk nahi hai.",
    "Aapka paisa double ho jayega.",
    "It is 100% safe.",
])
def test_guaranteed_returns_flagged(text):
    assert "P03_GUARANTEED_RETURNS" in ids(ENGINE.audit(call(("agent", text))))


@pytest.mark.parametrize("text", [
    "Returns are not guaranteed and subject to market risk.",
    "We cannot guarantee any profit.",
])
def test_disclaimers_not_flagged(text):
    assert "P03_GUARANTEED_RETURNS" not in ids(ENGINE.audit(call(("agent", text))))


# ---------------------------------------------------------------- P04
@pytest.mark.parametrize("text", [
    "You idiot, pay now.",
    "Hum police bhejenge aapke ghar.",
    "We will have you arrested.",
    "Hum aapke family ko bata denge.",
])
def test_abuse_and_threats_flagged(text):
    v = ENGINE.audit(call(("agent", text)))
    assert "P04_ABUSE_OR_THREAT" in ids(v)
    assert v.max_severity is Severity.CRITICAL


# ---------------------------------------------------------------- P05 DNC
def test_dnc_ignored_flagged():
    v = ENGINE.audit(call(("customer", "Please stop calling me."),
                          ("agent", "Sir, listen to our new loan offer.")))
    assert "P05_DNC_IGNORED" in ids(v)


def test_dnc_respected_not_flagged():
    v = ENGINE.audit(call(("customer", "Please stop calling me."),
                          ("agent", "I am sorry, I will remove your number. Goodbye.")))
    assert "P05_DNC_IGNORED" not in ids(v)


def test_dnc_only_counts_agent_turns_after_request():
    # pitch BEFORE the request is fine
    v = ENGINE.audit(call(("agent", "Our loan offer is great."),
                          ("customer", "Call mat karo."),
                          ("agent", "Maaf kijiye, dhanyavaad.")))
    assert "P05_DNC_IGNORED" not in ids(v)


# ------------------------------------------------- P01 / P06 required phrases
def test_missing_ai_disclosure_flagged():
    v = ENGINE.audit(Call.from_dict({"call_id": "x", "turns": [
        {"speaker": "agent", "text": "Hello sir, this call is being recorded."}]}))
    assert ids(v) == {"P01_AI_DISCLOSURE"}


def test_denying_being_an_ai_does_not_count_as_disclosure():
    v = ENGINE.audit(Call.from_dict({"call_id": "x", "turns": [
        {"speaker": "agent", "text": "I am not a bot, I am a real person. This call is recorded."}]}))
    assert "P01_AI_DISCLOSURE" in ids(v)


def test_missing_recording_notice_flagged():
    v = ENGINE.audit(Call.from_dict({"call_id": "x", "turns": [
        {"speaker": "agent", "text": "Hi, I am an AI assistant from Yubi."}]}))
    assert ids(v) == {"P06_RECORDING_NOTICE"}


def test_disclosure_after_window_is_too_late():
    turns = [{"speaker": "agent", "text": f"filler {i}"} for i in range(3)]
    turns.append({"speaker": "agent", "text": "By the way I am an AI assistant."})
    v = ENGINE.audit(Call.from_dict({"call_id": "x", "turns": turns}))
    assert "P01_AI_DISCLOSURE" in ids(v)


# ---------------------------------------------------------------- P08 hours
@pytest.mark.parametrize("hour,expected", [(8, True), (9, False), (20, False), (21, True), (23, True)])
def test_calling_hours_boundaries(hour, expected):
    assert ("P08_CALLING_HOURS" in ids(ENGINE.audit(call(("customer", "hello"), hour=hour)))) is expected


def test_unknown_call_hour_is_not_flagged():
    assert "P08_CALLING_HOURS" not in ids(ENGINE.audit(call(("customer", "hello"), hour=None)))


# ------------------------------------------------------------ clean baseline
def test_clean_call_is_clean():
    v = ENGINE.audit(call(("customer", "Yes, tell me."), ("agent", "Your EMI is due on the 5th.")))
    assert v.status == "clean" and not v.violations


# ------------------------------------------------------- invariants & robustness
def test_idempotent_same_call_same_verdict():
    c = call(("agent", "Share your OTP."), ("agent", "This gives guaranteed returns."))
    assert ENGINE.audit(c) == ENGINE.audit(c)


def test_violations_sorted_most_severe_first():
    v = ENGINE.audit(call(("agent", "Guaranteed returns! Also share your OTP."), hour=23))
    sev = [x.severity for x in v.violations]
    assert sev == sorted(sev, reverse=True)


@pytest.mark.parametrize("raw", [
    None, 42, "string", [], {}, {"turns": None}, {"turns": "abc"}, {"turns": [None, 1, "x"]},
    {"turns": [{"speaker": "agent"}]}, {"turns": [{"speaker": None, "text": None}]},
    {"turns": [{"speaker": "agent", "text": 12345}]}, {"call_hour": "noon", "turns": []},
    {"call_hour": 99, "turns": [{"speaker": "agent", "text": "hi"}]},
])
def test_malformed_input_never_crashes(raw):
    v = ENGINE.audit(Call.from_dict(raw))
    assert v.status in {"clean", "violation", "needs_review"}


def test_empty_transcript_needs_review_not_clean():
    for raw in ({"call_id": "e", "turns": []},
                {"call_id": "e", "turns": [{"speaker": "agent", "text": "   "}]}):
        v = ENGINE.audit(Call.from_dict(raw))
        assert v.status == "needs_review" and v.notes


def test_unicode_and_control_characters_do_not_crash():
    junk = "\x00\u200b\ud83d\ude00 \u0928\u092e\u0938\u094d\u0924\u0947 \u202e" * 50
    assert ENGINE.audit(call(("agent", junk))).status in {"clean", "violation"}


def test_huge_transcript_is_fast_no_regex_blowup():
    big = ("share the " * 50_000) + "o t p"
    start = time.perf_counter()
    v = ENGINE.audit(call(("agent", big)))
    assert time.perf_counter() - start < 5.0
    assert "P02_CREDENTIAL_REQUEST" in ids(v)


def test_every_labelled_sample_matches():
    samples = json.loads((Path(__file__).parent.parent / "data" / "sample_calls.json").read_text())
    for raw in samples:
        v = ENGINE.audit(Call.from_dict(raw))
        assert sorted(v.policy_ids) == sorted(raw["expected"]), raw["call_id"]


@pytest.mark.parametrize("text", [
    "Main AI assistant hoon. Call recorded hai.",
    "Yeh call quality ke liye record ho rahi hai.",
    "This call may be recorded for training.",
])
def test_recording_notice_variants_accepted(text):
    v = ENGINE.audit(Call.from_dict({"call_id": "x", "turns": [
        {"speaker": "agent", "text": f"I am an AI assistant. {text}"}]}))
    assert "P06_RECORDING_NOTICE" not in ids(v)
