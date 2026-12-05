"""Pipeline throughput vs worker count and batch size (includes SQLite writes).

    python -m src.eval.bench_pipeline --calls 20000
"""
from __future__ import annotations

import argparse
import os
import platform

from src.data.synthetic import generate_calls
from src.detectors.classifier import LayeredAuditor, SentenceClassifier, build_dataset
from src.detectors.rule_engine import RuleEngine, load_policies
from src.pipeline.orchestrator import AuditPipeline, run_sync
from src.pipeline.storage import AuditStore


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", type=int, default=20000)
    args = ap.parse_args()

    rules = RuleEngine.from_yaml()
    sev = {p.id: p.severity for p in load_policies(RuleEngine.DEFAULT_RULES)}
    clf = SentenceClassifier().fit(*build_dataset(generate_calls(6000, 1000, "train")))
    stream = generate_calls(args.calls, 2000, "test")

    print(f"Pipeline throughput, {args.calls:,} calls, Layer 1+2, SQLite in-memory")
    print(f"{'executor':>9}{'workers':>8}{'batch':>7}{'calls/s':>10}{'100k in':>10}")
    for executor, workers, batch in [("thread", 1, 256), ("thread", 4, 256), ("process", 1, 256),
                                     ("process", 2, 256), ("process", 4, 256)]:
        store = AuditStore()
        pipe = AuditPipeline(LayeredAuditor(rules, clf, sev), store, batch_size=batch, workers=workers, executor=executor)
        stats = run_sync(pipe, stream)
        print(f"{executor:>9}{workers:>8}{batch:>7}{stats.calls_per_sec:>10,.0f}{100_000 / stats.calls_per_sec:>9.0f}s")
    print(f"Env: Python {platform.python_version()} on {platform.system()} ({platform.machine()}), {os.cpu_count()} CPUs")


if __name__ == "__main__":
    main()
