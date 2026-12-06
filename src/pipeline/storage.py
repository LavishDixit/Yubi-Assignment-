"""SQLite verdict store with idempotent writes.

Invariants
* One row per call_id in `verdicts`, ever (PRIMARY KEY).
* Re-submitting the same call with the same verdict is a no-op ("unchanged").
* A changed verdict (new rules/model) REPLACES the call's violation rows inside
  one transaction, so violations are never duplicated or half-written.
* Same call_id with different content: last write wins (ordering across
  concurrent workers is not guaranteed; documented trade-off).
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

from src.policies.models import Verdict

SCHEMA = """
CREATE TABLE IF NOT EXISTS verdicts (
    call_id      TEXT PRIMARY KEY,
    content_hash TEXT NOT NULL,
    fingerprint  TEXT NOT NULL,
    status       TEXT NOT NULL,
    max_severity TEXT,
    notes        TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS violations (
    call_id    TEXT NOT NULL REFERENCES verdicts(call_id) ON DELETE CASCADE,
    policy_id  TEXT NOT NULL,
    severity   TEXT NOT NULL,
    detector   TEXT NOT NULL,
    turn_index INTEGER,
    evidence   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_violations_call ON violations(call_id);
CREATE INDEX IF NOT EXISTS idx_verdicts_status ON verdicts(status);
"""


def fingerprint(verdict: Verdict) -> str:
    return hashlib.sha256(json.dumps(verdict.to_dict(), sort_keys=True).encode()).hexdigest()


@dataclass
class UpsertResult:
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0

    def __iadd__(self, other: "UpsertResult") -> "UpsertResult":
        self.inserted += other.inserted
        self.updated += other.updated
        self.unchanged += other.unchanged
        return self


class AuditStore:
    def __init__(self, path: str | Path = ":memory:"):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path))
        self._conn.execute("PRAGMA foreign_keys = ON")
        if str(path) != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA synchronous = NORMAL")
        self._conn.executescript(SCHEMA)

    def close(self) -> None:
        self._conn.close()

    # ---------------------------------------------------------------- writes
    def upsert(self, items: Iterable[tuple[str, str, Verdict]]) -> UpsertResult:
        """items: (call_id, content_hash, verdict). One transaction for the whole batch."""
        res = UpsertResult()
        with self._conn:
            cur = self._conn.cursor()
            for call_id, content_hash, verdict in items:
                fp = fingerprint(verdict)
                row = cur.execute(
                    "SELECT content_hash, fingerprint FROM verdicts WHERE call_id = ?", (call_id,)
                ).fetchone()
                sev = verdict.max_severity.name if verdict.max_severity else None
                notes = json.dumps(list(verdict.notes))
                if row is None:
                    cur.execute(
                        "INSERT INTO verdicts VALUES (?,?,?,?,?,?)",
                        (call_id, content_hash, fp, verdict.status, sev, notes),
                    )
                    res.inserted += 1
                elif row == (content_hash, fp):
                    res.unchanged += 1
                    continue
                else:
                    cur.execute("DELETE FROM violations WHERE call_id = ?", (call_id,))
                    cur.execute(
                        "UPDATE verdicts SET content_hash=?, fingerprint=?, status=?, max_severity=?, notes=? "
                        "WHERE call_id=?",
                        (content_hash, fp, verdict.status, sev, notes, call_id),
                    )
                    res.updated += 1
                cur.executemany(
                    "INSERT INTO violations VALUES (?,?,?,?,?,?)",
                    [(call_id, v.policy_id, v.severity.name, v.detector, v.turn_index, v.evidence)
                     for v in verdict.violations],
                )
        return res

    # ----------------------------------------------------------------- reads
    def count(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM verdicts").fetchone()[0]

    def violation_row_count(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM violations").fetchone()[0]

    def get(self, call_id: str) -> Optional[dict[str, Any]]:
        row = self._conn.execute(
            "SELECT call_id, status, max_severity, notes FROM verdicts WHERE call_id = ?", (call_id,)
        ).fetchone()
        if row is None:
            return None
        viols = self._conn.execute(
            "SELECT policy_id, severity, detector, turn_index, evidence FROM violations "
            "WHERE call_id = ? ORDER BY rowid", (call_id,)
        ).fetchall()
        return {
            "call_id": row[0], "status": row[1], "max_severity": row[2], "notes": json.loads(row[3]),
            "violations": [dict(zip(("policy_id", "severity", "detector", "turn_index", "evidence"), v)) for v in viols],
        }

    def list_calls(self, statuses: tuple[str, ...] = ("violation", "needs_review"), limit: int = 50) -> list[str]:
        """Call ids with the given statuses, most severe first."""
        marks = ",".join("?" for _ in statuses)
        rows = self._conn.execute(
            f"SELECT call_id FROM verdicts WHERE status IN ({marks}) ORDER BY CASE max_severity "
            "WHEN 'CRITICAL' THEN 0 WHEN 'HIGH' THEN 1 WHEN 'MEDIUM' THEN 2 WHEN 'LOW' THEN 3 ELSE 4 END, call_id LIMIT ?",
            (*statuses, limit))
        return [r[0] for r in rows]

    def policies_by_call(self) -> dict[str, set[str]]:
        out: dict[str, set[str]] = {r[0]: set() for r in self._conn.execute("SELECT call_id FROM verdicts")}
        for call_id, pid in self._conn.execute("SELECT call_id, policy_id FROM violations"):
            out[call_id].add(pid)
        return out

    def summary(self) -> dict[str, Any]:
        q = self._conn.execute
        return {
            "total_calls": self.count(),
            "by_status": dict(q("SELECT status, COUNT(*) FROM verdicts GROUP BY status ORDER BY status")),
            "by_max_severity": dict(q(
                "SELECT COALESCE(max_severity,'NONE'), COUNT(*) FROM verdicts GROUP BY 1 ORDER BY 1")),
            "calls_per_policy": dict(q(
                "SELECT policy_id, COUNT(DISTINCT call_id) FROM violations GROUP BY policy_id ORDER BY policy_id")),
            "violations_per_detector": dict(q(
                "SELECT detector, COUNT(*) FROM violations GROUP BY detector ORDER BY detector")),
        }
