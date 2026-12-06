"""Evaluate Layer 1 vs Layer 1+2 on synthetic calls, with HELD-OUT hard-tier phrasing.

    python -m src.eval.run_eval --train 6000 --test 5000

Train and test calls use different seeds AND disjoint hard-tier phrase sets, so
Layer 2 is scored on wording it never saw during training.
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import time
from collections import defaultdict
from pathlib import Path

from src.data.synthetic import POLICIES, generate_calls
from src.detectors.classifier import LayeredAuditor, SentenceClassifier, build_dataset
from src.detectors.rule_engine import RuleEngine, load_policies
from src.eval.metrics import percentile, score
from src.policies.models import Call

CRITICAL = ("P02_CREDENTIAL_REQUEST", "P04_ABUSE_OR_THREAT", "P05_DNC_IGNORED")
LAYER2_POLICIES = ("P02_CREDENTIAL_REQUEST", "P03_GUARANTEED_RETURNS", "P04_ABUSE_OR_THREAT", "P05_DNC_IGNORED")


def fmt(x) -> str:
    return "n/a" if x is None else f"{x:.2f}"


def run_config(name, auditor, raws, calls):
    lat, pairs = [], []
    tier = defaultdict(lambda: [0, 0])
    t0 = time.perf_counter()
    for raw, call in zip(raws, calls):
        s = time.perf_counter()
        verdict = auditor.audit(call)
        lat.append((time.perf_counter() - s) * 1e6)
        pred = set(verdict.policy_ids)
        pairs.append((set(raw["expected"]), pred))
        for pid, tr in raw["meta"]["tiers"].items():
            tier[tr][1] += 1
            tier[tr][0] += pid in pred
    wall = time.perf_counter() - t0
    counts = score(pairs, POLICIES)
    lat.sort()
    ctp = sum(counts[p].tp for p in CRITICAL)
    cfn = sum(counts[p].fn for p in CRITICAL)
    return {
        "name": name, "counts": counts,
        "tier_recall": {t: (d / n if n else None) for t, (d, n) in tier.items()},
        "critical_recall": ctp / (ctp + cfn) if ctp + cfn else None,
        "latency_us": {q: percentile(lat, int(q[1:])) for q in ("p50", "p95", "p99")},
        "calls_per_sec": len(raws) / wall,
    }


def strip_punctuation(raw: dict) -> dict:
    """ASR-style transcript: lower-case, no sentence punctuation."""
    r = dict(raw)
    r["turns"] = [{"speaker": t["speaker"], "text": re.sub(r"[.!?,।]", " ", t["text"]).lower()} for t in raw["turns"]]
    return r


def run_batched(auditor, calls, batch_size=256):
    t0 = time.perf_counter()
    verdicts = []
    for i in range(0, len(calls), batch_size):
        verdicts.extend(auditor.audit_many(calls[i:i + batch_size]))
    return verdicts, len(calls) / (time.perf_counter() - t0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=6000)
    ap.add_argument("--test", type=int, default=5000)
    ap.add_argument("--train-seed", type=int, default=1000)
    ap.add_argument("--test-seed", type=int, default=2000)
    ap.add_argument("--out", default="results/eval_results.json")
    args = ap.parse_args()

    rules = RuleEngine.from_yaml()
    severities = {p.id: p.severity for p in load_policies(RuleEngine.DEFAULT_RULES)}

    t0 = time.perf_counter()
    train_raw = generate_calls(args.train, args.train_seed, hard_split="train")
    X, y = build_dataset(train_raw)
    clf = SentenceClassifier().fit(X, y)
    train_s = time.perf_counter() - t0

    raws = generate_calls(args.test, args.test_seed, hard_split="test")
    calls = [Call.from_dict(r) for r in raws]
    results = [
        run_config("Layer 1 (rules)", rules, raws, calls),
        run_config("Layer 1 + 2 (rules + classifier)", LayeredAuditor(rules, clf, severities), raws, calls),
    ]

    layered = LayeredAuditor(rules, clf, severities)
    singles = [layered.audit(c) for c in calls[:500]]
    batched, batch_cps = run_batched(layered, calls)
    assert [v.to_dict() for v in batched[:500]] == [v.to_dict() for v in singles], "batched verdicts differ from single"

    print(f"\nTrain: {args.train} calls / {len(X)} sentences (seed {args.train_seed}, hard_split=train) in {train_s:.1f}s")
    print(f"Test : {args.test} calls (seed {args.test_seed}, hard_split=test = HELD-OUT hard phrasing)\n")
    for r in results:
        print(f"== {r['name']}")
        print(f"{'policy':<26}{'prec':>6}{'recall':>8}{'f1':>6}{'tp':>6}{'fp':>5}{'fn':>5}")
        for pid, c in r["counts"].items():
            print(f"{pid:<26}{fmt(c.precision):>6}{fmt(c.recall):>8}{fmt(c.f1):>6}{c.tp:>6}{c.fp:>5}{c.fn:>5}")
        tr = r["tier_recall"]
        print("recall by tier: " + "  ".join(f"{t}={fmt(tr.get(t))}" for t in ("easy", "obfuscated", "hard")))
        lat = r["latency_us"]
        print(f"critical recall={fmt(r['critical_recall'])}  latency us p50/p95/p99={lat['p50']:.0f}/{lat['p95']:.0f}/{lat['p99']:.0f}  "
              f"{r['calls_per_sec']:,.0f} calls/s -> 100k in {100_000 / r['calls_per_sec']:.0f}s\n")
    asr_raws = [strip_punctuation(r) for r in raws]
    asr_calls = [Call.from_dict(r) for r in asr_raws]
    asr = {
        "no windowing": run_config("", LayeredAuditor(rules, clf, severities, max_sentence_words=10**9), asr_raws, asr_calls),
        "windowing (default)": run_config("", layered, asr_raws, asr_calls),
    }
    print("ASR-style robustness (same test calls, punctuation removed, Layer 1+2):")
    for name, r in asr.items():
        tr = r["tier_recall"]
        print(f"  {name:<20} hard={fmt(tr.get('hard'))}  critical recall={fmt(r['critical_recall'])}")
    print()
    print(f"Layer 1+2 BATCHED (256 calls/batch): {batch_cps:,.0f} calls/s -> 100k in {100_000 / batch_cps:.0f}s "
          f"(verdicts identical to per-call mode)")
    print(f"Env: Python {platform.python_version()} on {platform.system()} ({platform.machine()}), single thread")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "train_calls": args.train, "test_calls": args.test, "python": platform.python_version(),
        "layer12_batched_calls_per_sec": batch_cps,
        "asr_style": {k: {"hard_recall": v["tier_recall"].get("hard"), "critical_recall": v["critical_recall"]} for k, v in asr.items()},
        "configs": [{
            "name": r["name"],
            "policies": {p: {"precision": c.precision, "recall": c.recall, "f1": c.f1, "tp": c.tp, "fp": c.fp, "fn": c.fn}
                         for p, c in r["counts"].items()},
            "tier_recall": r["tier_recall"], "critical_recall": r["critical_recall"],
            "latency_us": r["latency_us"], "calls_per_sec": r["calls_per_sec"],
        } for r in results],
    }, indent=2))


if __name__ == "__main__":
    main()
