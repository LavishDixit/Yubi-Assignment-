"""Audit a JSON file of call transcripts.

    python -m src.cli calls.json [--db results/audit.db] [--judge] [--show 20]

calls.json: a list of {"call_id": "...", "call_hour": 14, "turns": [{"speaker": "agent"|"customer", "text": "..."}]}
`--judge` enables Layer 3 with an LLM judge IF ANTHROPIC_API_KEY is set (otherwise ambiguous cases go to review).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.data.synthetic import generate_calls
from src.detectors.classifier import LayeredAuditor, SentenceClassifier, build_dataset
from src.detectors.judge import NullJudge, build_judge_from_env
from src.detectors.layer3 import JudgedAuditor
from src.detectors.rule_engine import RuleEngine, load_policies
from src.pipeline.orchestrator import AuditPipeline, run_sync
from src.pipeline.storage import AuditStore


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("calls", help="JSON file containing a list of calls")
    ap.add_argument("--db", default="results/audit.db")
    ap.add_argument("--judge", action="store_true", help="use the LLM judge when ANTHROPIC_API_KEY is set")
    ap.add_argument("--show", type=int, default=20, help="how many flagged calls to print")
    ap.add_argument("--report", help="also write a static HTML report to this path")
    args = ap.parse_args(argv)

    data = json.loads(Path(args.calls).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        print("error: input must be a JSON list of calls", file=sys.stderr)
        return 2

    policies = load_policies(RuleEngine.DEFAULT_RULES)
    severities = {p.id: p.severity for p in policies}
    rules = RuleEngine(policies)
    clf = SentenceClassifier().fit(*build_dataset(generate_calls(6000, 1000, "train")))
    auditor = LayeredAuditor(rules, clf, severities)
    if args.judge:
        judge = build_judge_from_env({p.id: p.name for p in policies})
        if isinstance(judge, NullJudge):
            print("note: ANTHROPIC_API_KEY not set -> no LLM judge; ambiguous cases go to review", file=sys.stderr)
        auditor = JudgedAuditor(auditor, judge, severities)

    store = AuditStore(args.db)
    stats = run_sync(AuditPipeline(auditor, store, batch_size=256, workers=1), data)
    s = store.summary()
    print(f"audited {stats.submitted} calls in {stats.elapsed_s:.1f}s -> {args.db}")
    print(f"status: {s['by_status']}  severity: {s['by_max_severity']}")
    print(f"calls per policy: {s['calls_per_policy']}")
    for cid in store.list_calls(limit=args.show):
        d = store.get(cid)
        print(f"\n{d['call_id']}: {d['status']}" + (f"  notes={d['notes']}" if d["notes"] else ""))
        for v in d["violations"]:
            print(f"  {v['severity']:<9}{v['policy_id']:<26}[{v['detector']}] {v['evidence']}")
    if args.report:
        from src.report import build_report
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(build_report(store), encoding="utf-8")
        print(f"\nreport written to {args.report}")
    store.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
