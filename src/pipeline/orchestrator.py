"""Async audit pipeline: producer -> bounded queue -> N workers -> bounded queue -> single writer.

Design
* Bounded queues give backpressure: a slow database or model cannot make the
  producer buffer 100k calls in memory.
* Audit work is CPU-bound, so workers hand batches to a thread pool via
  run_in_executor and the event loop stays responsive. (Regex holds the GIL, so
  threads give limited speed-up; the scale-out path is a process pool / sharded
  workers -- see SUBMISSION.md section 7.)
* Exactly ONE writer owns the SQLite connection, so no write contention.
* Fail-safe: a crashing batch never drops calls; each becomes `needs_review`.
* Idempotent: ids are stable (anon ids are content hashes) and the store upserts.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import time
from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from src.detectors.classifier import LayeredAuditor
from src.pipeline.storage import AuditStore, UpsertResult
from src.policies.models import Call, Verdict


def stable_call_id(raw: Any) -> str:
    """Use the caller's id when present; otherwise a deterministic content hash (never collide garbage)."""
    if isinstance(raw, Mapping):
        cid = raw.get("call_id")
        if isinstance(cid, (str, int)) and str(cid).strip():
            return str(cid)
    blob = json.dumps(raw, sort_keys=True, default=str)[:100_000]
    return "anon_" + hashlib.sha256(blob.encode()).hexdigest()[:16]


def content_hash(call: Call) -> str:
    blob = json.dumps([[t.speaker.value, t.text] for t in call.turns] + [call.call_hour])
    return hashlib.sha256(blob.encode()).hexdigest()


def prepare(raw: Any) -> tuple[str, str, Call]:
    cid = stable_call_id(raw)
    call = Call.from_dict({**raw, "call_id": cid}) if isinstance(raw, Mapping) else Call(call_id=cid)
    return cid, content_hash(call), call


_PROC_AUDITOR: LayeredAuditor | None = None


def _proc_init(auditor: LayeredAuditor) -> None:
    global _PROC_AUDITOR
    _PROC_AUDITOR = auditor


def _proc_audit(calls: list[Call]) -> list[Verdict]:
    assert _PROC_AUDITOR is not None
    return _PROC_AUDITOR.audit_many(calls)


@dataclass
class PipelineStats:
    submitted: int = 0
    batches: int = 0
    failed_batches: int = 0
    store: UpsertResult = field(default_factory=UpsertResult)
    elapsed_s: float = 0.0

    @property
    def calls_per_sec(self) -> float:
        return self.submitted / self.elapsed_s if self.elapsed_s else 0.0


class AuditPipeline:
    def __init__(self, auditor: LayeredAuditor, store: AuditStore, batch_size: int = 256,
                 workers: int = 2, queue_depth: int = 4, executor: str = "thread"):
        if batch_size < 1 or workers < 1 or queue_depth < 1:
            raise ValueError("batch_size, workers and queue_depth must be >= 1")
        if executor not in {"thread", "process"}:
            raise ValueError("executor must be 'thread' or 'process'")
        self.executor = executor
        self.auditor, self.store = auditor, store
        self.batch_size, self.workers, self.queue_depth = batch_size, workers, queue_depth

    # ------------------------------------------------------------- batch step
    @staticmethod
    def _wrap(batch: Sequence[tuple[str, str, Call]], verdicts: Sequence[Verdict]) -> list[tuple[str, str, Verdict]]:
        return [(cid, h, v) for (cid, h, _), v in zip(batch, verdicts)]

    @staticmethod
    def _failed(batch: Sequence[tuple[str, str, Call]], exc: Exception) -> list[tuple[str, str, Verdict]]:
        note = f"pipeline_error:{type(exc).__name__}"  # never drop calls: mark them for human review
        return [(cid, h, Verdict(cid, "needs_review", (), (note,))) for cid, h, _ in batch]

    def _audit_batch(self, batch: Sequence[tuple[str, str, Call]]) -> tuple[list[tuple[str, str, Verdict]], bool]:
        try:
            return self._wrap(batch, self.auditor.audit_many([c for _, _, c in batch])), False
        except Exception as exc:
            return self._failed(batch, exc), True

    # -------------------------------------------------------------------- run
    async def run(self, raw_calls: Iterable[Any]) -> PipelineStats:
        loop = asyncio.get_running_loop()
        stats = PipelineStats()
        audit_q: asyncio.Queue = asyncio.Queue(maxsize=self.queue_depth)
        write_q: asyncio.Queue = asyncio.Queue(maxsize=self.queue_depth)
        t0 = time.perf_counter()

        async def producer() -> None:
            batch: list[tuple[str, str, Call]] = []
            for raw in raw_calls:
                batch.append(prepare(raw))
                stats.submitted += 1
                if len(batch) >= self.batch_size:
                    await audit_q.put(batch)  # blocks when workers are saturated (backpressure)
                    batch = []
            if batch:
                await audit_q.put(batch)
            for _ in range(self.workers):
                await audit_q.put(None)

        async def worker(pool: Executor) -> None:
            while (batch := await audit_q.get()) is not None:
                if self.executor == "process":
                    try:
                        verdicts = await loop.run_in_executor(pool, _proc_audit, [c for _, _, c in batch])
                        results, failed = self._wrap(batch, verdicts), False
                    except Exception as exc:
                        results, failed = self._failed(batch, exc), True
                else:
                    results, failed = await loop.run_in_executor(pool, self._audit_batch, batch)
                stats.batches += 1
                stats.failed_batches += failed
                await write_q.put(results)

        async def writer() -> None:
            while (results := await write_q.get()) is not None:
                stats.store += self.store.upsert(results)

        pool: Executor = (
            ProcessPoolExecutor(max_workers=self.workers, initializer=_proc_init, initargs=(self.auditor,))
            if self.executor == "process" else ThreadPoolExecutor(max_workers=self.workers)
        )
        with pool:
            writer_task = asyncio.create_task(writer())
            await asyncio.gather(producer(), *(worker(pool) for _ in range(self.workers)))
            await write_q.put(None)
            await writer_task
        stats.elapsed_s = time.perf_counter() - t0
        return stats


def run_sync(pipeline: AuditPipeline, raw_calls: Iterable[Any]) -> PipelineStats:
    return asyncio.run(pipeline.run(raw_calls))
