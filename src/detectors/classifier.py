"""Layer 2: sentence-level classifier (TF-IDF char+word n-grams -> logistic regression).

Why this design
* No model download, no GPU: trains in seconds, so `docker build` stays fast and
  results are reproducible offline (all dependencies pinned).
* Char n-grams survive spelling variation / Hinglish transliteration; word
  bigrams add a little phrase context.
* Sentence level (not call level): a violation is one sentence in a long call;
  call-level bag-of-words would drown it in boilerplate.
* One multinomial model: labels = none | P02 | P03 | P04 | DNC_REQUEST.
  Agent sentences may only yield P02/P03/P04; customer sentences only DNC_REQUEST.

Known limits (stated honestly in SUBMISSION.md): sparse lexical features cannot
reason about meaning; paraphrases with no shared vocabulary will be missed.
That residual is what Layer 3 (LLM judge) is for.
"""
from __future__ import annotations

from typing import Any, Iterable, Sequence

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from src.detectors.rule_engine import RuleEngine, normalize, split_sentences
from src.policies.models import (
    EVIDENCE_MAX_CHARS,
    Call,
    Severity,
    Speaker,
    Verdict,
    Violation,
)

NONE = "none"
DNC_LABEL = "DNC_REQUEST"
AGENT_LABELS = ("P02_CREDENTIAL_REQUEST", "P03_GUARANTEED_RETURNS", "P04_ABUSE_OR_THREAT")
DETECTOR_NAME = "classifier"

# Real ASR transcripts often lack punctuation, so a whole turn can arrive as ONE long "sentence" that dilutes
# the signal. Sentences longer than MAX_SENTENCE_WORDS are scored as overlapping word windows instead.
# Punctuated, short sentences (the normal case) are untouched.
WINDOW_WORDS = 10
WINDOW_STRIDE = 5
MAX_SENTENCE_WORDS = 14


def window_sentence(sentence: str, max_words: int = MAX_SENTENCE_WORDS) -> list[str]:
    words = sentence.split()
    if len(words) <= max_words:
        return [sentence]
    out, k = [], 0
    while True:
        out.append(" ".join(words[k:k + WINDOW_WORDS]))
        if k + WINDOW_WORDS >= len(words):
            return out
        k += WINDOW_STRIDE


def build_dataset(raw_calls: Iterable[dict[str, Any]]) -> tuple[list[str], list[str]]:
    """Sentence-level (text, label) pairs from generator output + its injection metadata."""
    sentences: list[str] = []
    labels: list[str] = []
    for raw in raw_calls:
        by_turn: dict[int, dict[str, str]] = {}
        for inj in raw["meta"]["injected"]:
            by_turn.setdefault(inj["turn"], {})[normalize(inj["text"])] = inj["policy"]
        for i, turn in enumerate(raw["turns"]):
            lookup = by_turn.get(i, {})
            for s in split_sentences(normalize(turn["text"])):
                sentences.append(s)
                labels.append(lookup.get(s, NONE))
    return sentences, labels


def make_pipeline() -> Pipeline:
    return Pipeline([
        ("features", FeatureUnion([
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)),
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")),
        ])),
        ("clf", LogisticRegression(C=10.0, max_iter=2000, class_weight="balanced")),
    ])


class SentenceClassifier:
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self._pipe: Pipeline | None = None

    @property
    def is_fitted(self) -> bool:
        return self._pipe is not None

    def fit(self, sentences: Sequence[str], labels: Sequence[str]) -> "SentenceClassifier":
        pipe = make_pipeline()
        pipe.fit(list(sentences), list(labels))
        self._pipe = pipe
        return self

    def predict(self, sentences: Sequence[str]) -> list[tuple[str, float]]:
        """(label, probability) per sentence; labels below threshold collapse to NONE."""
        if self._pipe is None:
            raise RuntimeError("classifier is not fitted")
        if not sentences:
            return []
        proba = self._pipe.predict_proba(list(sentences))
        classes = self._pipe.classes_
        out = []
        for row in proba:
            j = int(row.argmax())
            label, p = str(classes[j]), float(row[j])
            out.append((label, p) if label != NONE and p >= self.threshold else (NONE, p))
        return out


class LayeredAuditor:
    """Layer 1 (rules) always runs; Layer 2 adds what rules missed. Never removes a rule finding.

    `audit` handles one call; `audit_many` scores all sentences of a batch in ONE
    classifier call (amortises sklearn's fixed per-call overhead) and returns
    exactly the same verdicts as calling `audit` per call.
    """

    def __init__(self, rules: RuleEngine, clf: SentenceClassifier | None, severities: dict[str, Severity],
                 max_sentence_words: int = MAX_SENTENCE_WORDS):
        self.rules = rules
        self.clf = clf
        self.severities = severities
        self.max_sentence_words = max_sentence_words  # set very large to disable windowing (for ablations)

    # ------------------------------------------------------------------ API
    def audit(self, call: Call) -> Verdict:
        return self.audit_many([call])[0]

    def audit_many(self, calls: Sequence[Call]) -> list[Verdict]:
        bases = [self.rules.audit(c) for c in calls]
        if self.clf is None:
            return bases
        todo = [i for i, b in enumerate(bases) if b.status != "needs_review"]
        items = {i: self._items(calls[i]) for i in todo}
        flat = [sent for i in todo for (_, _, sent) in items[i]]
        try:
            preds = self.clf.predict(flat)
        except Exception as exc:  # fail-safe: broken Layer 2 never hides or invents verdicts silently
            return [self._failsafe(b, exc) if i in items else b for i, b in enumerate(bases)]
        out = list(bases)
        pos = 0
        for i in todo:
            n = len(items[i])
            extra = self._violations(calls[i], items[i], preds[pos:pos + n], bases[i].policy_ids)
            pos += n
            if extra:
                merged = sorted(
                    (*bases[i].violations, *extra),
                    key=lambda v: (-int(v.severity), v.policy_id, -1 if v.turn_index is None else v.turn_index),
                )
                out[i] = Verdict(bases[i].call_id, "violation", tuple(merged), bases[i].notes)
        return out

    # ------------------------------------------------------------ internals
    @staticmethod
    def _failsafe(base: Verdict, exc: Exception) -> Verdict:
        note = f"layer2_error:{type(exc).__name__}"
        status = base.status if base.violations else "needs_review"
        return Verdict(base.call_id, status, base.violations, base.notes + (note,))

    def _items(self, call: Call) -> list[tuple[int, Speaker, str]]:
        return [(i, t.speaker, w) for i, t in enumerate(call.turns)
                for s in split_sentences(normalize(t.text)) for w in window_sentence(s, self.max_sentence_words)]

    def _violations(self, call: Call, items, preds, already: frozenset[str]) -> list[Violation]:
        found: dict[str, Violation] = {}
        dnc_request_at: int | None = None
        for (idx, speaker, sent), (label, _p) in zip(items, preds):
            if label == NONE:
                continue
            if speaker is Speaker.AGENT and label in AGENT_LABELS and label not in already and label not in found:
                ev = sent if len(sent) <= EVIDENCE_MAX_CHARS else sent[: EVIDENCE_MAX_CHARS - 1] + "…"
                found[label] = Violation(label, self.severities[label], DETECTOR_NAME, idx, ev)
            elif speaker is Speaker.CUSTOMER and label == DNC_LABEL and dnc_request_at is None:
                dnc_request_at = idx
        out = list(found.values())
        if dnc_request_at is not None and "P05_DNC_IGNORED" not in already:
            v = self.rules.dnc_followup(call, dnc_request_at)
            if v is not None:
                out.append(Violation(v.policy_id, v.severity, DETECTOR_NAME, v.turn_index, v.evidence))
        return out
