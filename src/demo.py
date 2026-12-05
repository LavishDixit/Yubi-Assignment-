"""One-command demo: audit the sample calls end-to-end and compare with labels.

    python -m src.demo          (or: make run)
Exit code is non-zero if any verdict disagrees with the labelled sample.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from src.detectors.rule_engine import RuleEngine
from src.policies.models import Call

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample_calls.json"


def main() -> int:
    engine = RuleEngine.from_yaml()
    samples = json.loads(SAMPLE.read_text(encoding="utf-8"))
    mismatches = 0
    print(f"{'call_id':<26}{'status':<14}{'severity':<10}policies")
    print("-" * 78)
    for raw in samples:
        verdict = engine.audit(Call.from_dict(raw))
        got = sorted(verdict.policy_ids)
        want = sorted(raw.get("expected", []))
        ok = got == want
        mismatches += not ok
        sev = verdict.max_severity.name if verdict.max_severity else "-"
        print(f"{verdict.call_id:<26}{verdict.status:<14}{sev:<10}{', '.join(got) or '-'}"
              f"{'' if ok else f'   <-- expected {want}'}")
    print("-" * 78)
    print(f"{len(samples) - mismatches}/{len(samples)} verdicts match labels")
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
