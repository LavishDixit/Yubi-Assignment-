import asyncio

import pytest

from src.data.synthetic import generate_calls
from src.detectors.classifier import LayeredAuditor, SentenceClassifier, build_dataset
from src.detectors.rule_engine import RuleEngine, load_policies
from src.pipeline.orchestrator import AuditPipeline, prepare, run_sync, stable_call_id
from src.pipeline.storage import AuditStore
from src.policies.models import Call, Severity, Verdict, Violation

RULES = RuleEngine.from_yaml()
SEVERITIES = {p.id: p.severity for p in load_policies(RuleEngine.DEFAULT_RULES)}


@pytest.fixture(scope="module")
def auditor():
    X, y = build_dataset(generate_calls(1200, seed=31, hard_split="train"))
    return LayeredAuditor(RULES, SentenceClassifier().fit(X, y), SEVERITIES)


def viol(pid="P02_CREDENTIAL_REQUEST", sev=Severity.CRITICAL):
    return Violation(pid, sev, "rules", 1, "evidence")


# ------------------------------------------------------------------ storage
def test_store_upsert_is_idempotent():
    s = AuditStore()
    v = Verdict("c1", "violation", (viol(), viol("P03_GUARANTEED_RETURNS", Severity.HIGH)))
    assert s.upsert([("c1", "h", v)]).inserted == 1
    r = s.upsert([("c1", "h", v)])
    assert (r.inserted, r.updated, r.unchanged) == (0, 0, 1)
    assert s.count() == 1 and s.violation_row_count() == 2  # no duplicate violation rows


def test_store_changed_verdict_replaces_violations_not_appends():
    s = AuditStore()
    s.upsert([("c1", "h", Verdict("c1", "violation", (viol(), viol("P04_ABUSE_OR_THREAT"))))])
    r = s.upsert([("c1", "h", Verdict("c1", "clean"))])
    assert r.updated == 1
    assert s.violation_row_count() == 0 and s.get("c1")["status"] == "clean"


def test_store_changed_content_updates_row():
    s = AuditStore()
    v = Verdict("c1", "clean")
    s.upsert([("c1", "hash-A", v)])
    assert s.upsert([("c1", "hash-B", v)]).updated == 1 and s.count() == 1


def test_store_get_missing_returns_none():
    assert AuditStore().get("nope") is None


def test_store_survives_reopen(tmp_path):
    path = tmp_path / "a.db"
    s = AuditStore(path)
    s.upsert([("c1", "h", Verdict("c1", "violation", (viol(),)))])
    s.close()
    assert AuditStore(path).get("c1")["violations"][0]["policy_id"] == "P02_CREDENTIAL_REQUEST"


# ---------------------------------------------------------------------- ids
def test_garbage_gets_distinct_stable_ids():
    assert stable_call_id(None) == stable_call_id(None)
    assert stable_call_id(None) != stable_call_id(42)
    assert stable_call_id({"call_id": "x1"}) == "x1"
    assert stable_call_id({"call_id": "  "}).startswith("anon_")


# ----------------------------------------------------------------- pipeline
def test_every_input_produces_exactly_one_row(auditor):
    raws = generate_calls(700, seed=41, hard_split="test")
    store = AuditStore()
    stats = run_sync(AuditPipeline(auditor, store, batch_size=64, workers=3), raws)
    assert stats.submitted == 700 and store.count() == 700 and stats.store.inserted == 700


def test_pipeline_matches_direct_auditor(auditor):
    raws = generate_calls(300, seed=42, hard_split="test")
    store = AuditStore()
    run_sync(AuditPipeline(auditor, store, batch_size=50, workers=2), raws)
    stored = store.policies_by_call()
    for raw in raws:
        assert stored[raw["call_id"]] == set(auditor.audit(Call.from_dict(raw)).policy_ids)


def test_workers_do_not_change_results(auditor):
    raws = generate_calls(400, seed=43, hard_split="test")
    out = []
    for w in (1, 4):
        store = AuditStore()
        run_sync(AuditPipeline(auditor, store, batch_size=32, workers=w), raws)
        out.append(store.policies_by_call())
    assert out[0] == out[1]


def test_rerun_is_idempotent(auditor):
    raws = generate_calls(300, seed=44, hard_split="test")
    store = AuditStore()
    pipe = AuditPipeline(auditor, store, batch_size=64)
    run_sync(pipe, raws)
    again = run_sync(pipe, raws)
    assert again.store.inserted == 0 and again.store.updated == 0 and again.store.unchanged == 300
    assert store.count() == 300


def test_duplicate_ids_in_stream_collapse_to_one_row(auditor):
    raws = generate_calls(50, seed=45)
    store = AuditStore()
    run_sync(AuditPipeline(auditor, store, batch_size=7, workers=1), raws + raws)
    assert store.count() == 50


def test_garbage_input_is_stored_not_dropped_not_crashing(auditor):
    garbage = [None, 42, "text", [], {}, {"turns": "abc"}, {"call_id": "g1", "turns": [None, 3]},
               {"turns": [{"speaker": "agent", "text": 12345}]}]
    store = AuditStore()
    stats = run_sync(AuditPipeline(auditor, store, batch_size=3, workers=2), garbage)
    assert stats.submitted == len(garbage)
    assert store.count() == len({prepare(g)[0] for g in garbage})  # distinct ids, none dropped
    assert store.get("g1")["status"] == "needs_review"


def test_crashing_auditor_marks_needs_review_and_keeps_going():
    class Boom:
        def audit_many(self, calls):
            raise RuntimeError("boom")

    raws = generate_calls(120, seed=46)
    store = AuditStore()
    stats = run_sync(AuditPipeline(Boom(), store, batch_size=40, workers=2), raws)  # type: ignore[arg-type]
    assert stats.failed_batches == 3 and store.count() == 120
    assert store.summary()["by_status"] == {"needs_review": 120}
    assert store.get(raws[0]["call_id"])["notes"] == ["pipeline_error:RuntimeError"]


def test_tiny_queues_do_not_deadlock(auditor):
    raws = generate_calls(500, seed=47)
    store = AuditStore()
    stats = run_sync(AuditPipeline(auditor, store, batch_size=8, workers=2, queue_depth=1), raws)
    assert store.count() == 500 and stats.batches == 63


def test_empty_stream_is_fine(auditor):
    store = AuditStore()
    stats = run_sync(AuditPipeline(auditor, store), [])
    assert stats.submitted == 0 and store.count() == 0


def test_invalid_config_rejected(auditor):
    with pytest.raises(ValueError):
        AuditPipeline(auditor, AuditStore(), batch_size=0)


def test_works_with_rules_only_auditor():
    raws = generate_calls(100, seed=48)
    store = AuditStore()
    run_sync(AuditPipeline(LayeredAuditor(RULES, None, SEVERITIES), store), raws)
    assert store.count() == 100


def test_process_executor_gives_identical_results(auditor):
    raws = generate_calls(300, seed=49, hard_split="test")
    results = []
    for executor in ("thread", "process"):
        store = AuditStore()
        stats = run_sync(AuditPipeline(auditor, store, batch_size=64, workers=2, executor=executor), raws)
        assert stats.failed_batches == 0
        results.append(store.policies_by_call())
    assert results[0] == results[1]


def test_unknown_executor_rejected(auditor):
    with pytest.raises(ValueError):
        AuditPipeline(auditor, AuditStore(), executor="gpu")
