"""Core data models for the voice-agent audit pipeline.

Everything here is immutable and tolerant of garbage input: a malformed
transcript must never crash the pipeline, it must degrade to an explicit
"needs_review" verdict (see RuleEngine.audit).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any, Mapping, Optional

EVIDENCE_MAX_CHARS = 160


class Severity(IntEnum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4

    @classmethod
    def parse(cls, value: Any) -> "Severity":
        try:
            return cls[str(value).strip().upper()]
        except KeyError as exc:
            raise ValueError(f"unknown severity: {value!r}") from exc


class Speaker(str, Enum):
    AGENT = "agent"
    CUSTOMER = "customer"
    UNKNOWN = "unknown"

    @classmethod
    def parse(cls, value: Any) -> "Speaker":
        s = value.strip().lower() if isinstance(value, str) else ""
        if s in {"agent", "bot", "assistant", "ai"}:
            return cls.AGENT
        if s in {"customer", "user", "caller", "human"}:
            return cls.CUSTOMER
        return cls.UNKNOWN


@dataclass(frozen=True)
class Turn:
    speaker: Speaker
    text: str


@dataclass(frozen=True)
class Call:
    call_id: str
    turns: tuple[Turn, ...] = ()
    call_hour: Optional[int] = None  # local hour 0-23, None if unknown

    @property
    def is_auditable(self) -> bool:
        """False for empty / blank transcripts (nothing to judge)."""
        return any(t.text.strip() for t in self.turns)

    @classmethod
    def from_dict(cls, raw: Any) -> "Call":
        """Tolerant constructor: never raises on malformed input."""
        if not isinstance(raw, Mapping):
            return cls(call_id="invalid")
        call_id = str(raw.get("call_id") or "unknown")
        turns: list[Turn] = []
        raw_turns = raw.get("turns")
        if isinstance(raw_turns, (list, tuple)):
            for t in raw_turns:
                if not isinstance(t, Mapping):
                    continue
                text = t.get("text")
                if text is None:
                    text = ""
                elif not isinstance(text, str):
                    text = str(text)
                turns.append(Turn(Speaker.parse(t.get("speaker")), text))
        hour = raw.get("call_hour")
        if isinstance(hour, bool) or not isinstance(hour, int) or not 0 <= hour <= 23:
            hour = None
        return cls(call_id=call_id, turns=tuple(turns), call_hour=hour)


@dataclass(frozen=True)
class Policy:
    id: str
    name: str
    severity: Severity
    kind: str  # pattern | required_phrase | dnc | call_hours | semantic
    layer: str = "rules"  # rules | classifier | llm
    speaker: str = "agent"  # agent | customer | any
    patterns: tuple[str, ...] = ()
    exclude_patterns: tuple[str, ...] = ()
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Violation:
    policy_id: str
    severity: Severity
    detector: str
    turn_index: Optional[int] = None
    evidence: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "severity": self.severity.name,
            "detector": self.detector,
            "turn_index": self.turn_index,
            "evidence": self.evidence,
        }


@dataclass(frozen=True)
class Verdict:
    call_id: str
    status: str  # clean | violation | needs_review
    violations: tuple[Violation, ...] = ()
    notes: tuple[str, ...] = ()

    @property
    def max_severity(self) -> Optional[Severity]:
        return max((v.severity for v in self.violations), default=None)

    @property
    def policy_ids(self) -> frozenset[str]:
        return frozenset(v.policy_id for v in self.violations)

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "status": self.status,
            "max_severity": self.max_severity.name if self.max_severity else None,
            "violations": [v.to_dict() for v in self.violations],
            "notes": list(self.notes),
        }
