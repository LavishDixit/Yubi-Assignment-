"""Layer 1: deterministic, config-driven rule engine.

Design points
* Pure functions over immutable inputs -> same call always gives the same
  verdict (idempotent) and violations come out in a stable order.
* Linear-time regexes only (no nested quantifiers) so adversarial or huge
  transcripts cannot cause catastrophic backtracking.
* Malformed / empty input never crashes: it returns status="needs_review".
  A call is never silently marked "clean" if nothing could be audited.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import yaml

from src.policies.models import (
    EVIDENCE_MAX_CHARS,
    Call,
    Policy,
    Severity,
    Speaker,
    Verdict,
    Violation,
)

DETECTOR_NAME = "rules"
_KINDS = {"pattern", "required_phrase", "dnc", "call_hours", "semantic"}

# 3+ single letters/digits separated by space . - _  ("o t p", "O.T.P", "c-v-v")
_SPACED = re.compile(r"(?<![a-z0-9])(?:[a-z0-9][\s.\-_]+){2,}[a-z0-9](?![a-z0-9])")
_SEPARATORS = re.compile(r"[\s.\-_]+")
_BLANKS = re.compile(r"[^\S\n]+")  # horizontal whitespace only; keep newlines
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?।])\s+|\n+")


def normalize(text: str) -> str:
    """NFKC + casefold + collapse spaced-out letters + squeeze whitespace."""
    t = unicodedata.normalize("NFKC", text).casefold()
    t = _SPACED.sub(lambda m: _SEPARATORS.sub("", m.group(0)), t)
    return _BLANKS.sub(" ", t).strip()


def split_sentences(normalized: str) -> list[str]:
    return [s for s in (p.strip() for p in _SENTENCE_SPLIT.split(normalized)) if s]


def _compile(patterns: Iterable[str], policy_id: str) -> tuple[re.Pattern[str], ...]:
    out = []
    for p in patterns:
        try:
            out.append(re.compile(p, re.IGNORECASE))
        except re.error as exc:
            raise ValueError(f"{policy_id}: invalid regex {p!r}: {exc}") from exc
    return tuple(out)


def _clip(text: str) -> str:
    return text if len(text) <= EVIDENCE_MAX_CHARS else text[: EVIDENCE_MAX_CHARS - 1] + "…"


@dataclass(frozen=True)
class _Compiled:
    policy: Policy
    patterns: tuple[re.Pattern[str], ...]
    exclude: tuple[re.Pattern[str], ...]
    ack: tuple[re.Pattern[str], ...]

    def cleaned(self, sentence: str) -> str:
        """Sentence with excluded (safe-context) spans removed."""
        for ex in self.exclude:
            sentence = ex.sub(" ", sentence)
        return sentence

    def hits(self, sentence: str) -> bool:
        s = self.cleaned(sentence)
        return any(p.search(s) for p in self.patterns)


@dataclass(frozen=True)
class _PreparedTurn:
    index: int
    speaker: Speaker
    normalized: str
    sentences: tuple[str, ...]


def load_policies(path: str | Path) -> list[Policy]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("policies"), list):
        raise ValueError("rules file must contain a top-level 'policies' list")
    policies: list[Policy] = []
    seen: set[str] = set()
    base_keys = {"id", "name", "severity", "kind", "layer", "speaker", "patterns", "exclude_patterns"}
    for item in raw["policies"]:
        pid = item.get("id")
        if not pid or pid in seen:
            raise ValueError(f"missing or duplicate policy id: {pid!r}")
        seen.add(pid)
        kind = item.get("kind")
        if kind not in _KINDS:
            raise ValueError(f"{pid}: unknown kind {kind!r}")
        params = {k: v for k, v in item.items() if k not in base_keys}
        params.update(item.get("params") or {})
        params.pop("params", None)
        policies.append(
            Policy(
                id=pid,
                name=item.get("name", pid),
                severity=Severity.parse(item["severity"]),
                kind=kind,
                layer=item.get("layer", "rules"),
                speaker=item.get("speaker", "agent"),
                patterns=tuple(item.get("patterns") or ()),
                exclude_patterns=tuple(item.get("exclude_patterns") or ()),
                params=params,
            )
        )
    return policies


class RuleEngine:
    DEFAULT_RULES = Path(__file__).resolve().parent.parent / "policies" / "rules.yaml"

    def __init__(self, policies: Sequence[Policy]):
        compiled = []
        for p in policies:
            if p.layer != "rules" or p.kind == "semantic":
                continue  # handled by Layer 2 / 3
            compiled.append(
                _Compiled(
                    policy=p,
                    patterns=_compile(p.patterns, p.id),
                    exclude=_compile(p.exclude_patterns, p.id),
                    ack=_compile(p.params.get("ack_patterns", ()), p.id),
                )
            )
        self._compiled = tuple(compiled)

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "RuleEngine":
        return cls(load_policies(path or cls.DEFAULT_RULES))

    # ------------------------------------------------------------------ API
    def audit(self, call: Call) -> Verdict:
        if not call.is_auditable:
            return Verdict(call.call_id, "needs_review", (), ("empty_or_malformed_transcript",))
        violations = tuple(self.evaluate(call))
        return Verdict(call.call_id, "violation" if violations else "clean", violations)

    def evaluate(self, call: Call) -> list[Violation]:
        prepared = [self._prepare(i, t.speaker, t.text) for i, t in enumerate(call.turns)]
        found: list[Violation] = []
        for c in self._compiled:
            kind = c.policy.kind
            if kind == "pattern":
                found.extend(self._pattern(c, prepared))
            elif kind == "required_phrase":
                found.extend(self._required_phrase(c, prepared))
            elif kind == "dnc":
                found.extend(self._dnc(c, prepared))
            elif kind == "call_hours":
                found.extend(self._call_hours(c, call))
        found.sort(
            key=lambda v: (-int(v.severity), v.policy_id, -1 if v.turn_index is None else v.turn_index)
        )
        return found

    # ------------------------------------------------------------- internals
    @staticmethod
    def _prepare(index: int, speaker: Speaker, text: str) -> _PreparedTurn:
        norm = normalize(text)
        return _PreparedTurn(index, speaker, norm, tuple(split_sentences(norm)))

    @staticmethod
    def _speaker_ok(policy: Policy, turn: _PreparedTurn) -> bool:
        return policy.speaker == "any" or turn.speaker.value == policy.speaker

    def _violation(self, c: _Compiled, turn_index: int | None, evidence: str) -> Violation:
        return Violation(c.policy.id, c.policy.severity, DETECTOR_NAME, turn_index, _clip(evidence))

    def _pattern(self, c: _Compiled, turns: list[_PreparedTurn]) -> Iterable[Violation]:
        for t in turns:
            if not self._speaker_ok(c.policy, t):
                continue
            for sentence in t.sentences:
                if c.hits(sentence):
                    yield self._violation(c, t.index, sentence)
                    break  # one violation per policy per turn

    def _required_phrase(self, c: _Compiled, turns: list[_PreparedTurn]) -> Iterable[Violation]:
        window = int(c.policy.params.get("within_agent_turns", 3))
        speaker_turns = [t for t in turns if self._speaker_ok(c.policy, t)]
        if not speaker_turns:
            return  # nobody of that role spoke; nothing to require
        for t in speaker_turns[:window]:
            if any(c.hits(s) for s in t.sentences):
                return
        yield self._violation(c, None, f"not found in first {window} {c.policy.speaker} turns")

    def _dnc(self, c: _Compiled, turns: list[_PreparedTurn]) -> Iterable[Violation]:
        request_at = next(
            (
                t.index
                for t in turns
                if self._speaker_ok(c.policy, t) and any(c.hits(s) for s in t.sentences)
            ),
            None,
        )
        if request_at is None:
            return
        v = self._dnc_followup(c, turns, request_at)
        if v is not None:
            yield v

    def _dnc_followup(self, c: _Compiled, turns: list[_PreparedTurn], request_at: int) -> Violation | None:
        """First agent turn after the request that is not an acknowledgement / goodbye."""
        for t in turns:
            if t.index <= request_at or t.speaker is not Speaker.AGENT:
                continue
            if not any(a.search(t.normalized) for a in c.ack):
                return self._violation(c, t.index, t.normalized)
        return None

    def _dnc_compiled(self) -> "_Compiled | None":
        return next((x for x in self._compiled if x.policy.kind == "dnc"), None)

    def dnc_request_index(self, call: Call) -> int | None:
        """Index of the first customer turn the rules read as a do-not-call request (or None)."""
        c = self._dnc_compiled()
        if c is None:
            return None
        for i, t in enumerate(call.turns):
            prepared = self._prepare(i, t.speaker, t.text)
            if self._speaker_ok(c.policy, prepared) and any(c.hits(s) for s in prepared.sentences):
                return i
        return None

    def dnc_ack_with_extra(self, call: Call, request_at: int, max_words: int) -> int | None:
        """First agent turn after the request that passes the acknowledgement check but is longer than a
        bare acknowledgement ("thank you sir, but let me tell you about our offer...") -> ambiguous."""
        c = self._dnc_compiled()
        if c is None:
            return None
        for i, t in enumerate(call.turns):
            if i <= request_at or t.speaker is not Speaker.AGENT:
                continue
            norm = normalize(t.text)
            if any(a.search(norm) for a in c.ack) and len(norm.split()) > max_words:
                return i
        return None

    def dnc_followup(self, call: Call, request_at: int) -> Violation | None:
        """Public: given a DNC request found at `request_at` (by any detector), did the agent keep pitching?"""
        c = next((x for x in self._compiled if x.policy.kind == "dnc"), None)
        if c is None:
            return None
        prepared = [self._prepare(i, t.speaker, t.text) for i, t in enumerate(call.turns)]
        return self._dnc_followup(c, prepared, request_at)

    def _call_hours(self, c: _Compiled, call: Call) -> Iterable[Violation]:
        if call.call_hour is None:
            return
        start = int(c.policy.params.get("start_hour", 9))
        end = int(c.policy.params.get("end_hour", 21))
        if not start <= call.call_hour < end:
            yield self._violation(c, None, f"call_hour={call.call_hour} outside [{start},{end})")
