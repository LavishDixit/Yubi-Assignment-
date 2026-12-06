"""Score the auditor on a hand-labelled JSON file (e.g. a blind set written by someone else).

    python -m src.eval.eval_labeled my_calls.json [--rules-only]

Each item: {"call_id": "...", "call_hour": 14, "turns": [...], "expected": ["P02_CREDENTIAL_REQUEST", ...]}
(`expected` = policy ids that SHOULD be flagged; [] for a clean call). Misses and false alarms are listed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data.synthetic import POLICIES, generate_calls
from src.detectors.classifier import LayeredAuditor, SentenceClassifier, build_dataset
from src.detectors.rule_engine import RuleEngine, load_policies
from src.eval.metrics import score
from src.policies.models import Call


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("calls")
    ap.add_argument("--rules-only", action="store_true")
    args = ap.parse_args(argv)

    data = json.loads(Path(args.calls).read_text(encoding="utf-8"))
    policies = load_policies(RuleEngine.DEFAULT_RULES)
    sev = {p.id: p.severity for p in policies}
    rules = RuleEngine(policies)
    clf = None if args.rules_only else SentenceClassifier().fit(*build_dataset(generate_calls(6000, 1000, "train")))
    auditor = LayeredAuditor(rules, clf, sev)

    pairs, problems = [], []
    for raw in data:
        v = auditor.audit(Call.from_dict(raw))
        exp, got = set(raw.get("expected", [])), set(v.policy_ids)
        pairs.append((exp, got))
        if exp != got:
            problems.append((v.call_id, sorted(exp - got), sorted(got - exp)))
    print(f"{len(data)} calls, layers: {'rules' if args.rules_only else 'rules + classifier'}\n")
    print(f"{'policy':<26}{'prec':>6}{'recall':>8}{'tp':>5}{'fp':>4}{'fn':>4}")
    for pid, c in score(pairs, POLICIES).items():
        if c.tp + c.fp + c.fn:
            p = "n/a" if c.precision is None else f"{c.precision:.2f}"
            r = "n/a" if c.recall is None else f"{c.recall:.2f}"
            print(f"{pid:<26}{p:>6}{r:>8}{c.tp:>5}{c.fp:>4}{c.fn:>4}")
    print(f"\nexact-match calls: {len(data) - len(problems)}/{len(data)}")
    for cid, missed, extra in problems[:30]:
        print(f"  {cid}: missed={missed} false_alarm={extra}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
