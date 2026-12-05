"""Evaluate Layer 1 on synthetic calls: precision/recall per policy and tier + latency.

    python -m src.eval.run_eval --n 5000 --seed 42
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from collections import defaultdict
from pathlib import Path

from src.data.synthetic import POLICIES, generate_calls
from src.detectors.rule_engine import RuleEngine
from src.eval.metrics import percentile, score
from src.policies.models import Call

CRITICAL = ("P02_CREDENTIAL_REQUEST", "P04_ABUSE_OR_THREAT", "P05_DNC_IGNORED")


def fmt(x):
    return "  n/a" if x is None else f"{x:5.2f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results/eval_results.json")
    args = ap.parse_args()

    engine = RuleEngine.from_yaml()
    raws = generate_calls(args.n, args.seed)
    calls = [Call.from_dict(r) for r in raws]

    latencies_us: list[float] = []
    pairs, by_tier = [], defaultdict(lambda: [0, 0])  # tier -> [detected, total]
    t0 = time.perf_counter()
    for raw, call in zip(raws, calls):
        s = time.perf_counter()
        verdict = engine.audit(call)
        latencies_us.append((time.perf_counter() - s) * 1e6)
        pred = set(verdict.policy_ids)
        pairs.append((set(raw["expected"]), pred))
        for pid, tier in raw["meta"]["tiers"].items():
            by_tier[tier][1] += 1
            by_tier[tier][0] += pid in pred
    wall = time.perf_counter() - t0

    counts = score(pairs, POLICIES)
    print(f"\nLayer 1 (rules) on {args.n} synthetic calls, seed={args.seed}\n")
    print(f"{'policy':<26}{'prec':>6}{'recall':>8}{'f1':>6}{'tp':>6}{'fp':>5}{'fn':>5}")
    for pid, c in counts.items():
        print(f"{pid:<26}{fmt(c.precision):>6}{fmt(c.recall):>8}{fmt(c.f1):>6}{c.tp:>6}{c.fp:>5}{c.fn:>5}")

    print("\nRecall by difficulty tier (injected violations detected):")
    for tier in ("easy", "obfuscated", "hard"):
        d, t = by_tier[tier]
        print(f"  {tier:<11}{d:>5}/{t:<5} = {d / t:.3f}" if t else f"  {tier:<11} none")

    crit_tp = sum(counts[p].tp for p in CRITICAL)
    crit_fn = sum(counts[p].fn for p in CRITICAL)
    crit_recall = crit_tp / (crit_tp + crit_fn) if crit_tp + crit_fn else None

    lat = sorted(latencies_us)
    p50, p95, p99 = (percentile(lat, q) for q in (50, 95, 99))
    cps = args.n / wall
    print(f"\nCritical-policy recall (all tiers): {fmt(crit_recall).strip()}")
    print(f"Latency per call (us): p50={p50:.0f} p95={p95:.0f} p99={p99:.0f}")
    print(f"Throughput: {cps:,.0f} calls/s single-thread -> 100k calls in {100_000 / cps:.1f}s")
    print(f"Env: Python {platform.python_version()} on {platform.system()} ({platform.machine()})")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "n": args.n, "seed": args.seed, "python": platform.python_version(),
        "policies": {p: {"precision": c.precision, "recall": c.recall, "f1": c.f1,
                         "tp": c.tp, "fp": c.fp, "fn": c.fn} for p, c in counts.items()},
        "tier_recall": {t: (d / n if n else None) for t, (d, n) in by_tier.items()},
        "critical_recall": crit_recall,
        "latency_us": {"p50": p50, "p95": p95, "p99": p99},
        "calls_per_sec": cps,
    }, indent=2))


if __name__ == "__main__":
    main()
