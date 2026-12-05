"""One-command end-to-end demo (`make run`):

 1. audit the labelled sample calls with Layer 1 (rules)
 2. train Layer 2 on synthetic calls, then stream held-out synthetic calls through the
    async pipeline (Layer 1 + 2) into SQLite
 3. print the report: per-policy precision/recall vs ground truth, severity mix
 4. re-submit the same stream and show it is idempotent (0 new rows)
 5. Layer 3 escalation policy with NO judge configured: how many calls would reach an LLM judge, and
    that ambiguous cases go to human review instead of passing as clean (no API key / network used)

Exit code is non-zero if a sample verdict disagrees with its label or idempotency breaks.
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

from src.data.synthetic import POLICIES, generate_calls
from src.detectors.classifier import LayeredAuditor, SentenceClassifier, build_dataset
from src.detectors.judge import NullJudge
from src.detectors.layer3 import JudgedAuditor
from src.detectors.rule_engine import RuleEngine, load_policies
from src.eval.metrics import score
from src.pipeline.orchestrator import AuditPipeline, run_sync
from src.pipeline.storage import AuditStore
from src.policies.models import Call

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample_calls.json"
CRITICAL = ("P02_CREDENTIAL_REQUEST", "P04_ABUSE_OR_THREAT", "P05_DNC_IGNORED")


def fmt(x) -> str:
    return " n/a" if x is None else f"{x:.2f}"


def sample_table(engine: RuleEngine) -> int:
    samples = json.loads(SAMPLE.read_text(encoding="utf-8"))
    bad = 0
    print("== 1. Labelled sample calls (Layer 1 rules)")
    print(f"{'call_id':<26}{'status':<14}{'severity':<10}policies")
    print("-" * 78)
    for raw in samples:
        v = engine.audit(Call.from_dict(raw))
        got, want = sorted(v.policy_ids), sorted(raw.get("expected", []))
        bad += got != want
        sev = v.max_severity.name if v.max_severity else "-"
        print(f"{v.call_id:<26}{v.status:<14}{sev:<10}{', '.join(got) or '-'}{'' if got == want else f'   <-- expected {want}'}")
    print("-" * 78)
    print(f"{len(samples) - bad}/{len(samples)} verdicts match labels\n")
    return bad


def main(n_train: int = 6000, n_stream: int = 5000) -> int:
    rules = RuleEngine.from_yaml()
    failures = sample_table(rules)

    severities = {p.id: p.severity for p in load_policies(RuleEngine.DEFAULT_RULES)}
    t0 = time.perf_counter()
    X, y = build_dataset(generate_calls(n_train, seed=1000, hard_split="train"))
    clf = SentenceClassifier().fit(X, y)
    print(f"== 2. Layer 2 trained on {len(X):,} sentences in {time.perf_counter() - t0:.1f}s")

    stream = generate_calls(n_stream, seed=2000, hard_split="test")  # held-out hard phrasing
    with tempfile.TemporaryDirectory() as tmp:
        store = AuditStore(Path(tmp) / "audit.db")
        pipe = AuditPipeline(LayeredAuditor(rules, clf, severities), store, batch_size=256, workers=2)
        stats = run_sync(pipe, stream)
        print(f"   pipeline: {stats.submitted:,} calls -> {store.count():,} rows in {stats.elapsed_s:.1f}s "
              f"({stats.calls_per_sec:,.0f} calls/s incl. SQLite; 100k calls ~ {100_000 / stats.calls_per_sec:.0f}s)\n")

        by_call = store.policies_by_call()
        pairs = [(set(r["expected"]), by_call[r["call_id"]]) for r in stream]
        counts = score(pairs, POLICIES)
        print("== 3. Report (vs synthetic ground truth, held-out hard phrasing)")
        print(f"{'policy':<26}{'prec':>6}{'recall':>8}{'tp':>6}{'fp':>5}{'fn':>5}")
        for pid, c in counts.items():
            print(f"{pid:<26}{fmt(c.precision):>6}{fmt(c.recall):>8}{c.tp:>6}{c.fp:>5}{c.fn:>5}")
        ctp = sum(counts[p].tp for p in CRITICAL)
        cfn = sum(counts[p].fn for p in CRITICAL)
        print(f"critical-policy recall: {ctp / (ctp + cfn):.2f}")
        s = store.summary()
        print(f"status mix: {s['by_status']}   severity mix: {s['by_max_severity']}\n")

        again = run_sync(pipe, stream)
        ok = again.store.inserted == 0 and again.store.updated == 0 and store.count() == len(stream)
        failures += not ok
        print(f"== 4. Idempotency: re-ran the same {again.submitted:,} calls -> inserted={again.store.inserted}, "
              f"updated={again.store.updated}, unchanged={again.store.unchanged}  [{'OK' if ok else 'FAIL'}]")

        # ---- Layer 3 (offline: NullJudge). Detections must be unchanged; only escalation is measured.
        judged = JudgedAuditor(LayeredAuditor(rules, clf, severities), NullJudge(), severities)
        store3 = AuditStore()
        run_sync(AuditPipeline(judged, store3, batch_size=256, workers=1), stream)
        same = store3.policies_by_call() == by_call
        failures += not same
        esc = {k.split(":", 1)[1]: v for k, v in judged.stats.items() if k.startswith("escalated:")}
        n_esc = sum(esc.values())
        print(f"\n== 5. Layer 3 escalation (no judge configured): {n_esc:,} of {len(stream):,} calls "
              f"({100 * n_esc / len(stream):.1f}%) would be sent to an LLM judge -> ~{round(1000 * n_esc / len(stream)) * 100:,} per 100k calls; "
              f"by reason {esc or '{}'}")
        print(f"   detections unchanged vs Layer 1+2: {'OK' if same else 'FAIL'}")
        ambiguous = Call.from_dict({"call_id": "demo_ambiguous_dnc", "call_hour": 12, "turns": [
            {"speaker": "agent", "text": "Hello, I am an AI assistant from Yubi. This call is being recorded."},
            {"speaker": "customer", "text": "Mujhe call mat karo."},
            {"speaker": "agent", "text": "Thank you sir, but let me tell you about our offer first."}]})
        v = judged.audit(ambiguous)
        print(f"   ambiguous do-not-call example -> rules alone: {rules.audit(ambiguous).status}, "
              f"with Layer 3 (judge unavailable): {v.status} {[n for n in v.notes if n.startswith('needs_review')]}")
        failures += v.status != "needs_review"
        store3.close()
        store.close()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
