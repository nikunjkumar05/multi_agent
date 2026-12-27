"""Persistent audit storage + in-memory ring buffer (Phase 7, N9).

The default store is file-backed SQLite (zero configuration).  If
``DATABASE_URL`` (or an explicit database URL) points at PostgreSQL, a
PostgreSQL backend is used instead; ``psycopg`` is an optional dependency.

No module-level database client is created here (v1 lesson).  CLI commands and
the FastAPI app open one store per process/request-lifecycle and pass it in.
"""
from __future__ import annotations

import importlib
import json
import logging
import os
import sqlite3
import threading
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, cast

from .config import settings
from .models import AuditEvent, RunResult

log = logging.getLogger(__name__)

EventCallback = Callable[[AuditEvent], None]


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def event_to_dict(event: AuditEvent) -> dict[str, Any]:
    return asdict(event)


def run_result_to_dict(result: RunResult) -> dict[str, Any]:
    """JSON-safe representation shared by the CLI and HTTP API."""
    return {
        "audit_id": result.audit_id,
        "task": result.task,
        "topology": result.topology,
        "final_topology": result.final_topology or result.topology,
        "status": result.status,
        "final_answer": result.final_answer,
        "total_cost_usd": result.total_cost_usd,
        "total_tokens": result.total_tokens,
        "steps": [asdict(step) for step in result.steps],
        "degradations": [asdict(deg) for deg in result.degradations],
        "audit_events": [event_to_dict(event) for event in result.audit_events],
    }


class AuditStore(Protocol):
    """Persistence contract used by the CLI, API, and ``AuditLog``."""

    backend: str

    def create_run(
        self, audit_id: str, task: str, budget_usd: float, *, topology: str = ""
    ) -> None: ...

    def append_event(self, audit_id: str, event: AuditEvent) -> None: ...

    def finish_run(self, audit_id: str, result: RunResult) -> None: ...

    def fail_run(self, audit_id: str, error: str) -> None: ...

    def get_run(self, audit_id: str) -> dict[str, Any] | None: ...

    def get_events(self, audit_id: str) -> list[dict[str, Any]]: ...

    def get_audit(self, audit_id: str) -> dict[str, Any] | None: ...

    def latest_run(self) -> dict[str, Any] | None: ...

    def close(self) -> None: ...


_SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    audit_id          TEXT PRIMARY KEY,
    task              TEXT NOT NULL,
    budget_usd        REAL NOT NULL,
    topology          TEXT NOT NULL DEFAULT '',
    final_topology    TEXT NOT NULL DEFAULT '',
    status            TEXT NOT NULL,
    final_answer      TEXT NOT NULL DEFAULT '',
    total_cost_usd    REAL NOT NULL DEFAULT 0,
    total_tokens      INTEGER NOT NULL DEFAULT 0,
    degradation_count INTEGER NOT NULL DEFAULT 0,
    degradations_json TEXT NOT NULL DEFAULT '[]',
    steps_json        TEXT NOT NULL DEFAULT '[]',
    error             TEXT NOT NULL DEFAULT '',
    created_at        TEXT NOT NULL,
    completed_at      TEXT
);
CREATE TABLE IF NOT EXISTS audit_events (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    audit_id       TEXT NOT NULL,
    kind           TEXT NOT NULL,
    from_topology  TEXT NOT NULL,
    to_topology    TEXT,
    action         TEXT NOT NULL,
    reason         TEXT NOT NULL,
    tokens         INTEGER NOT NULL,
    cost_usd       REAL NOT NULL,
    spent_fraction REAL NOT NULL,
    created_at     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_audit_events_audit_id
    ON audit_events(audit_id, id);
CREATE INDEX IF NOT EXISTS idx_runs_created_at
    ON runs(created_at);
"""

_POSTGRES_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS runs (
        audit_id          TEXT PRIMARY KEY,
        task              TEXT NOT NULL,
        budget_usd        DOUBLE PRECISION NOT NULL,
        topology          TEXT NOT NULL DEFAULT '',
        final_topology    TEXT NOT NULL DEFAULT '',
        status            TEXT NOT NULL,
        final_answer      TEXT NOT NULL DEFAULT '',
        total_cost_usd    DOUBLE PRECISION NOT NULL DEFAULT 0,
        total_tokens      BIGINT NOT NULL DEFAULT 0,
        degradation_count INTEGER NOT NULL DEFAULT 0,
        degradations_json TEXT NOT NULL DEFAULT '[]',
        steps_json        TEXT NOT NULL DEFAULT '[]',
        error             TEXT NOT NULL DEFAULT '',
        created_at        TEXT NOT NULL,
        completed_at      TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS audit_events (
        id             BIGSERIAL PRIMARY KEY,
        audit_id       TEXT NOT NULL,
        kind           TEXT NOT NULL,
        from_topology  TEXT NOT NULL,
        to_topology    TEXT,
        action         TEXT NOT NULL,
        reason         TEXT NOT NULL,
        tokens         BIGINT NOT NULL,
        cost_usd       DOUBLE PRECISION NOT NULL,
        spent_fraction DOUBLE PRECISION NOT NULL,
        created_at     TEXT NOT NULL
    )
    """,
    (
        "CREATE INDEX IF NOT EXISTS idx_audit_events_audit_id "
        "ON audit_events(audit_id, id)"
    ),
    "CREATE INDEX IF NOT EXISTS idx_runs_created_at ON runs(created_at)",
)


def _row_to_run(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    try:
        degradations = json.loads(out.pop("degradations_json", "[]") or "[]")
    except json.JSONDecodeError:
        degradations = []
    try:
        steps = json.loads(out.pop("steps_json", "[]") or "[]")
    except json.JSONDecodeError:
        steps = []
    out["degradations"] = degradations
    out["steps"] = steps
    return out


def _row_to_event(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "seq": row["id"],
        "audit_id": row["audit_id"],
        "kind": row["kind"],
        "from_topology": row["from_topology"],
        "to_topology": row["to_topology"],
        "action": row["action"],
        "reason": row["reason"],
        "tokens": row["tokens"],
        "cost_usd": row["cost_usd"],
        "spent_fraction": row["spent_fraction"],
        "created_at": row["created_at"],
    }


class SQLiteAuditStore:
    """File-backed SQLite store (``:memory:`` is supported for tests)."""

    backend = "sqlite"

    def __init__(self, path: str | Path = "bamas.db") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            parent = Path(self.path).expanduser().resolve().parent
            parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            self.path, check_same_thread=False, timeout=5.0
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(_SQLITE_SCHEMA)
            self._conn.commit()

    def __repr__(self) -> str:
        return f"SQLiteAuditStore({self.path!r})"

    def create_run(
        self, audit_id: str, task: str, budget_usd: float, *, topology: str = ""
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO runs (audit_id, task, budget_usd, topology, status, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (audit_id, task, float(budget_usd), topology, "running", _utc_now()),
            )
            self._conn.commit()

    def append_event(self, audit_id: str, event: AuditEvent) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO audit_events "
                "(audit_id, kind, from_topology, to_topology, action, reason, tokens, "
                "cost_usd, spent_fraction, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    audit_id,
                    event.kind,
                    event.from_topology,
                    event.to_topology,
                    event.action,
                    event.reason,
                    int(event.tokens),
                    float(event.cost_usd),
                    float(event.spent_fraction),
                    _utc_now(),
                ),
            )
            self._conn.commit()

    def finish_run(self, audit_id: str, result: RunResult) -> None:
        degradations = json.dumps(
            [asdict(deg) for deg in result.degradations], default=str
        )
        steps = json.dumps([asdict(step) for step in result.steps], default=str)
        with self._lock:
            self._conn.execute(
                "UPDATE runs SET topology = ?, final_topology = ?, status = ?, "
                "final_answer = ?, total_cost_usd = ?, total_tokens = ?, "
                "degradation_count = ?, degradations_json = ?, steps_json = ?, "
                "completed_at = ? WHERE audit_id = ?",
                (
                    result.topology,
                    result.final_topology or result.topology,
                    result.status,
                    result.final_answer,
                    float(result.total_cost_usd),
                    int(result.total_tokens),
                    len(result.degradations),
                    degradations,
                    steps,
                    _utc_now(),
                    audit_id,
                ),
            )
            self._conn.commit()

    def fail_run(self, audit_id: str, error: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE runs SET status = ?, error = ?, completed_at = ? "
                "WHERE audit_id = ?",
                ("failed", error, _utc_now(), audit_id),
            )
            self._conn.commit()

    def get_run(self, audit_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM runs WHERE audit_id = ?", (audit_id,)
            ).fetchone()
        return _row_to_run(dict(row)) if row is not None else None

    def get_events(self, audit_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM audit_events WHERE audit_id = ? ORDER BY id",
                (audit_id,),
            ).fetchall()
        return [_row_to_event(dict(row)) for row in rows]

    def get_audit(self, audit_id: str) -> dict[str, Any] | None:
        run = self.get_run(audit_id)
        if run is None:
            return None
        return {
            "audit_id": audit_id,
            "run": run,
            "events": self.get_events(audit_id),
        }

    def latest_run(self) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM runs ORDER BY created_at DESC, rowid DESC LIMIT 1"
            ).fetchone()
        return _row_to_run(dict(row)) if row is not None else None

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class PostgresAuditStore:
    """PostgreSQL store using ``psycopg`` (optional dependency)."""

    backend = "postgresql"

    def __init__(self, dsn: str) -> None:
        self.dsn = dsn
        self._ensure_schema()

    def __repr__(self) -> str:
        return "PostgresAuditStore(<DATABASE_URL>)"

    def _connect(self) -> Any:
        try:
            psycopg = importlib.import_module("psycopg")
            rows = importlib.import_module("psycopg.rows")
        except ImportError as exc:  # pragma: no cover - optional dependency guard
            raise RuntimeError(
                "PostgreSQL audit storage requires psycopg; "
                "install with: pip install 'bamas[postgres]'"
            ) from exc
        return psycopg.connect(self.dsn, row_factory=rows.dict_row)

    def _ensure_schema(self) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                for statement in _POSTGRES_SCHEMA:
                    cur.execute(statement)
            conn.commit()

    def create_run(
        self, audit_id: str, task: str, budget_usd: float, *, topology: str = ""
    ) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO runs (audit_id, task, budget_usd, topology, status, "
                    "created_at) VALUES (%s, %s, %s, %s, %s, %s)",
                    (audit_id, task, float(budget_usd), topology, "running", _utc_now()),
                )
            conn.commit()

    def append_event(self, audit_id: str, event: AuditEvent) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO audit_events "
                    "(audit_id, kind, from_topology, to_topology, action, reason, "
                    "tokens, cost_usd, spent_fraction, created_at) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                    (
                        audit_id,
                        event.kind,
                        event.from_topology,
                        event.to_topology,
                        event.action,
                        event.reason,
                        int(event.tokens),
                        float(event.cost_usd),
                        float(event.spent_fraction),
                        _utc_now(),
                    ),
                )
            conn.commit()

    def finish_run(self, audit_id: str, result: RunResult) -> None:
        degradations = json.dumps(
            [asdict(deg) for deg in result.degradations], default=str
        )
        steps = json.dumps([asdict(step) for step in result.steps], default=str)
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE runs SET topology = %s, final_topology = %s, status = %s, "
                    "final_answer = %s, total_cost_usd = %s, total_tokens = %s, "
                    "degradation_count = %s, degradations_json = %s, steps_json = %s, "
                    "completed_at = %s WHERE audit_id = %s",
                    (
                        result.topology,
                        result.final_topology or result.topology,
                        result.status,
                        result.final_answer,
                        float(result.total_cost_usd),
                        int(result.total_tokens),
                        len(result.degradations),
                        degradations,
                        steps,
                        _utc_now(),
                        audit_id,
                    ),
                )
            conn.commit()

    def fail_run(self, audit_id: str, error: str) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE runs SET status = %s, error = %s, completed_at = %s "
                    "WHERE audit_id = %s",
                    ("failed", error, _utc_now(), audit_id),
                )
            conn.commit()

    def get_run(self, audit_id: str) -> dict[str, Any] | None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT * FROM runs WHERE audit_id = %s", (audit_id,))
            row = cur.fetchone()
        return _row_to_run(cast(dict[str, Any], row)) if row is not None else None

    def get_events(self, audit_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT * FROM audit_events WHERE audit_id = %s ORDER BY id",
                (audit_id,),
            )
            rows = cur.fetchall()
        return [_row_to_event(cast(dict[str, Any], row)) for row in rows]

    def get_audit(self, audit_id: str) -> dict[str, Any] | None:
        run = self.get_run(audit_id)
        if run is None:
            return None
        return {
            "audit_id": audit_id,
            "run": run,
            "events": self.get_events(audit_id),
        }

    def latest_run(self) -> dict[str, Any] | None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT * FROM runs ORDER BY created_at DESC LIMIT 1")
            row = cur.fetchone()
        return _row_to_run(cast(dict[str, Any], row)) if row is not None else None

    def close(self) -> None:
        """Per-operation connections mean there is nothing to keep open."""


def resolve_database_url(database_url: str | Path | None = None) -> str:
    """Resolve explicit DB path/URL, ``DATABASE_URL``, or default SQLite."""
    if database_url is not None:
        raw = str(database_url)
    else:
        raw = os.getenv("DATABASE_URL") or settings.database_url
    raw = raw.strip()
    return raw or "sqlite:///./bamas.db"


def open_audit_store(database_url: str | Path | None = None) -> AuditStore:
    """Open the configured audit backend; no global client is cached."""
    raw = resolve_database_url(database_url)
    lowered = raw.lower()
    if lowered.startswith(("postgresql://", "postgres://")):
        return PostgresAuditStore(raw)
    if lowered.startswith("sqlite:///"):
        path = raw[len("sqlite:///"):]
        return SQLiteAuditStore(path or "./bamas.db")
    if lowered.startswith("sqlite://"):
        path = raw[len("sqlite://"):]
        return SQLiteAuditStore(path or "./bamas.db")
    if "://" in raw:
        scheme = raw.split("://", 1)[0]
        raise ValueError(
            f"unsupported audit database scheme {scheme!r}; "
            "use SQLite path or sqlite:///..., or postgresql://..."
        )
    return SQLiteAuditStore(raw)


class AuditLog:
    """Per-run ring buffer; optionally persists events and streams callbacks."""

    def __init__(
        self,
        maxlen: int | None = None,
        *,
        run_id: str | None = None,
        store: AuditStore | None = None,
        on_event: EventCallback | None = None,
    ) -> None:
        self._events: deque[AuditEvent] = deque(
            maxlen=settings.audit_ring_size if maxlen is None else maxlen
        )
        self.run_id: str = run_id or uuid.uuid4().hex
        self._store = store
        self._on_event = on_event

    def __len__(self) -> int:
        return len(self._events)

    def record(self, event: AuditEvent) -> None:
        self._events.append(event)
        if self._store is not None:
            try:
                self._store.append_event(self.run_id, event)
            except Exception:
                log.exception("failed to persist audit event for run %s", self.run_id)
        if self._on_event is not None:
            try:
                self._on_event(event)
            except Exception:
                log.exception("audit event callback failed for run %s", self.run_id)

    def events(self) -> list[AuditEvent]:
        return list(self._events)


__all__ = [
    "AuditLog",
    "AuditStore",
    "EventCallback",
    "PostgresAuditStore",
    "SQLiteAuditStore",
    "event_to_dict",
    "open_audit_store",
    "resolve_database_url",
    "run_result_to_dict",
]
