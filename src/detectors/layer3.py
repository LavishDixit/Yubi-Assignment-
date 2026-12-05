"""Layer 3: selective escalation to a judge, with strict merge rules.

Only a small, rule-selected slice of calls reaches the judge (cost control):
  verify_disclosure  rules flagged P01 -> ask the judge to double-check (may retract: HIGH, not critical)
  dnc_ambiguous      request found but the agent's reply is "ack word + more" -> rules cannot decide
  sample             optional deterministic sample of calls for P07 (misleading info), only if a judge exists

Invariants (tested)
* A judge can ADD violations; it can only RETRACT policies listed in `retractable` and never a CRITICAL one.
* Judge unavailable / low confidence on an ambiguous DNC call -> `needs_review` (never silently clean).
* A broken judge never changes Layer 1/2 findings. Same inputs + same judge -> same verdict (cached).
"""
from __future__ import annotations

import hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional, Sequence

from src.detectors.classifier import LayeredAuditor
from src.detectors.judge import Judge, JudgeFinding, NullJudge
from src.policies.models import EVIDENCE_MAX_CHARS, Call, Severity, Verdict, Violation

P01, P05, P07 = "P01_AI_DISCLOSURE", "P05_DNC_IGNORED", "P07_MISLEADING_INFO"
VERIFY, DNC_AMBIGUOUS, SAMPLE = "verify_disclosure", "dnc_ambiguous", "sample"
_CACHE_LIMIT = 100_000


@dataclass(frozen=True)
class Layer3Config:
    ack_max_words: int = 10
    min_confidence: float = 0.6
    sample_rate: float = 0.0
    max_escalations_per_batch: Optional[int] = None
    judge_workers: int = 4
    retractable: tuple[str, ...] = (P01,)


class JudgedAuditor:
    """Drop-in for LayeredAuditor (same audit / audit_many API)."""

    def __init__(self, base: LayeredAuditor, judge: Judge, severities: dict[str, Severity],
                 config: Layer3Config = Layer3Config()):
        self.base, self.judge, self.severities, self.cfg = base, judge, severities, config
        self.stats: Counter[str] = Counter()
        self._cache: dict[tuple, list[JudgeFinding]] = {}

    # ------------------------------------------------------------------ API
    def audit(self, call: Call) -> Verdict:
        return self.audit_many([call])[0]

    def audit_many(self, calls: Sequence[Call]) -> list[Verdict]:
        verdicts = self.base.audit_many(calls)
        plans = {i: q for i, (c, v) in enumerate(zip(calls, verdicts))
                 if v.status != "needs_review" and (q := self._plan(c, v))}
        order = list(plans)
        cap = self.cfg.max_escalations_per_batch
        allowed = order if cap is None else order[:cap]
        self.stats["skipped_by_cap"] += len(order) - len(allowed)
        for i in order:
            for reason in plans[i].values():
                self.stats[f"escalated:{reason}"] += 1

        outcomes = self._run_judge({i: (calls[i], plans[i]) for i in allowed})
        out = list(verdicts)
        for i in order:
            out[i] = self.merge(verdicts[i], plans[i], outcomes.get(i))
        return out

    # ------------------------------------------------------------- planning
    def _plan(self, call: Call, v: Verdict) -> dict[str, str]:
        q: dict[str, str] = {}
        if P01 in v.policy_ids:
            q[P01] = VERIFY
        if P05 not in v.policy_ids:
            rules = self.base.rules
            req = rules.dnc_request_index(call)
            if req is not None and rules.dnc_ack_with_extra(call, req, self.cfg.ack_max_words) is not None:
                q[P05] = DNC_AMBIGUOUS
        if (self.cfg.sample_rate > 0 and not isinstance(self.judge, NullJudge)
                and P07 in self.severities and self._sampled(call.call_id)):
            q[P07] = SAMPLE
        return q

    def _sampled(self, call_id: str) -> bool:
        h = int(hashlib.sha256(call_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        return h < self.cfg.sample_rate

    # ---------------------------------------------------------------- judge
    def _cache_key(self, call: Call, pids: tuple[str, ...]) -> tuple:
        blob = "\x1f".join(f"{t.speaker.value}:{t.text}" for t in call.turns)
        return (hashlib.sha256(blob.encode()).hexdigest(), pids)

    def _judge_one(self, call: Call, pids: tuple[str, ...]) -> Optional[list[JudgeFinding]]:
        key = self._cache_key(call, pids)
        if key in self._cache:
            return self._cache[key]
        try:
            findings = self.judge.judge(call, pids)
        except Exception:  # JudgeUnavailable or anything else: fall back to the safe path
            return None
        if len(self._cache) >= _CACHE_LIMIT:
            self._cache.clear()
        self._cache[key] = findings
        return findings

    def _run_judge(self, work: dict[int, tuple[Call, dict[str, str]]]) -> dict[int, Optional[list[JudgeFinding]]]:
        if not work:
            return {}
        items = [(i, c, tuple(sorted(q))) for i, (c, q) in work.items()]
        if len(items) > 1 and self.cfg.judge_workers > 1:
            with ThreadPoolExecutor(max_workers=min(self.cfg.judge_workers, len(items))) as pool:
                results = list(pool.map(lambda it: self._judge_one(it[1], it[2]), items))
        else:
            results = [self._judge_one(c, p) for _, c, p in items]
        out = {}
        for (i, _, _), r in zip(items, results):
            out[i] = r
            self.stats["judge_ok" if r is not None else "judge_unavailable"] += 1
        return out

    # ---------------------------------------------------------------- merge
    def merge(self, verdict: Verdict, questions: dict[str, str],
              findings: Optional[Sequence[JudgeFinding]]) -> Verdict:
        violations = list(verdict.violations)
        notes = list(verdict.notes)
        review = False
        by_policy = {f.policy_id: f for f in findings or ()}
        for pid, reason in questions.items():
            f = by_policy.get(pid)
            if f is None or f.confidence < self.cfg.min_confidence:  # unresolved -> safe path
                if reason != SAMPLE:
                    notes.append(f"judge_unresolved:{reason}")
                if reason == DNC_AMBIGUOUS:
                    notes.append(f"needs_review:{pid}")
                    review = True
                continue
            if f.violated:
                if all(v.policy_id != pid for v in violations):
                    ev = f"judge: {f.rationale}"[:EVIDENCE_MAX_CHARS]
                    violations.append(Violation(pid, self.severities[pid], "judge", None, ev))
                    self.stats["judge_added"] += 1
            elif pid in self.cfg.retractable:
                kept = [v for v in violations if not (v.policy_id == pid and v.severity < Severity.CRITICAL)]
                if len(kept) != len(violations):
                    violations = kept
                    notes.append(f"judge_retracted:{pid}")
                    self.stats["judge_retracted"] += 1
        violations.sort(key=lambda v: (-int(v.severity), v.policy_id, -1 if v.turn_index is None else v.turn_index))
        status = "violation" if violations else ("needs_review" if review else "clean")
        return Verdict(verdict.call_id, status, tuple(violations), tuple(notes))
