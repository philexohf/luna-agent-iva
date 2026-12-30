"""通用持久工作流模型：运行、步骤与追加型事件（领域无关）。

P1 最小实现使用 SQLite 三张表：
  - workflow_runs  当前运行状态与轻量投影/不透明元数据
  - step_runs      步骤尝试与结果引用
  - workflow_events 追加型事实记录（幂等键去重）

引擎不解释 scope_id、projection 或 metadata 的领域含义；领域层通过映射与钩子读写。
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import uuid
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

RUN_STATUSES = frozenset({
    "running", "waiting_approval", "waiting_job", "paused", "uncertain", "cancelled", "finished",
})
STEP_STATUSES = frozenset({
    "running", "waiting_approval", "waiting_job", "succeeded", "failed", "cancelled",
})

_SCHEMA = """
CREATE TABLE IF NOT EXISTS workflow_runs (
    run_id TEXT PRIMARY KEY,
    schema_version INTEGER NOT NULL DEFAULT 2,
    owner TEXT NOT NULL,
    scope_id TEXT NOT NULL,
    workflow_key TEXT NOT NULL,
    workflow_version TEXT NOT NULL,
    definition_hash TEXT NOT NULL,
    status TEXT NOT NULL,
    pause_reason TEXT,
    current_step_id TEXT,
    current_attempt INTEGER NOT NULL DEFAULT 1,
    rounds INTEGER NOT NULL DEFAULT 0,
    round_limit INTEGER,
    last_success_tool TEXT,
    last_success_round INTEGER,
    context_revision TEXT,
    history_start INTEGER,
    history_size INTEGER,
    history_hash TEXT,
    lease_owner TEXT,
    projection_json TEXT NOT NULL DEFAULT '{}',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_workflow_runs_scope ON workflow_runs(scope_id, updated_at);

CREATE TABLE IF NOT EXISTS step_runs (
    step_run_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    step_id TEXT NOT NULL,
    node_type TEXT NOT NULL,
    attempt INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL,
    decision_id TEXT,
    job_id TEXT,
    idempotency_key TEXT NOT NULL,
    input_hash TEXT,
    output_hash TEXT,
    result_ref TEXT,
    error_class TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    started_at TEXT,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_step_runs_run ON step_runs(run_id);

CREATE TABLE IF NOT EXISTS workflow_events (
    event_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    step_run_id TEXT,
    type TEXT NOT NULL,
    actor TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    payload_hash TEXT NOT NULL,
    payload_ref TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(run_id, idempotency_key)
);
CREATE INDEX IF NOT EXISTS idx_workflow_events_run ON workflow_events(run_id, seq);
"""


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class WorkflowRun:
    run_id: str
    owner: str
    scope_id: str
    workflow_key: str
    workflow_version: str
    definition_hash: str
    status: str = "running"
    pause_reason: str | None = None
    current_step_id: str | None = None
    current_attempt: int = 1
    rounds: int = 0
    round_limit: int | None = None
    last_success_tool: str | None = None
    last_success_round: int | None = None
    context_revision: str | None = None
    history_start: int | None = None
    history_size: int | None = None
    history_hash: str | None = None
    lease_owner: str | None = None
    projection: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=_now_iso)
    updated_at: str = field(default_factory=_now_iso)
    finished_at: str | None = None
    schema_version: int = 2

    def to_record(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "schema_version": self.schema_version,
            "owner": self.owner,
            "scope_id": self.scope_id,
            "workflow_key": self.workflow_key,
            "workflow_version": self.workflow_version,
            "definition_hash": self.definition_hash,
            "status": self.status,
            "pause_reason": self.pause_reason,
            "current_step_id": self.current_step_id,
            "current_attempt": int(self.current_attempt),
            "rounds": int(self.rounds),
            "round_limit": self.round_limit,
            "last_success_tool": self.last_success_tool,
            "last_success_round": self.last_success_round,
            "context_revision": self.context_revision,
            "history_start": self.history_start,
            "history_size": self.history_size,
            "history_hash": self.history_hash,
            "lease_owner": self.lease_owner,
            "projection_json": json.dumps(self.projection, ensure_ascii=False, sort_keys=True),
            "metadata_json": json.dumps(self.metadata, ensure_ascii=False, sort_keys=True),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "finished_at": self.finished_at,
        }

    @classmethod
    def from_record(cls, row: sqlite3.Row | dict[str, Any]) -> "WorkflowRun":
        data = dict(row)
        projection = json.loads(data.get("projection_json") or "{}")
        metadata = json.loads(data.get("metadata_json") or "{}")
        return cls(
            run_id=str(data["run_id"]),
            schema_version=int(data.get("schema_version", 2)),
            owner=str(data["owner"]),
            scope_id=str(data["scope_id"]),
            workflow_key=str(data["workflow_key"]),
            workflow_version=str(data["workflow_version"]),
            definition_hash=str(data["definition_hash"]),
            status=str(data["status"]),
            pause_reason=data.get("pause_reason"),
            current_step_id=data.get("current_step_id"),
            current_attempt=int(data.get("current_attempt") or 1),
            rounds=int(data.get("rounds") or 0),
            round_limit=data.get("round_limit"),
            last_success_tool=data.get("last_success_tool"),
            last_success_round=data.get("last_success_round"),
            context_revision=data.get("context_revision"),
            history_start=data.get("history_start"),
            history_size=data.get("history_size"),
            history_hash=data.get("history_hash"),
            lease_owner=data.get("lease_owner"),
            projection=projection if isinstance(projection, dict) else {},
            metadata=metadata if isinstance(metadata, dict) else {},
            created_at=str(data.get("created_at") or _now_iso()),
            updated_at=str(data.get("updated_at") or _now_iso()),
            finished_at=data.get("finished_at"),
        )


class WorkflowStore:
    """SQLite 持久化；每次操作使用独立连接，便于 CLI/Web 多进程协作。"""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn, conn:
            conn.executescript(_SCHEMA)

    def create_run(self, run: WorkflowRun) -> None:
        if run.status not in RUN_STATUSES:
            raise ValueError(f"invalid workflow status: {run.status}")
        record = run.to_record()
        with closing(self._connect()) as conn, conn:
            old_ids = [row["run_id"] for row in conn.execute(
                "SELECT run_id FROM workflow_runs WHERE scope_id = ?", (run.scope_id,)
            )]
            for old_id in old_ids:
                conn.execute("DELETE FROM workflow_events WHERE run_id = ?", (old_id,))
                conn.execute("DELETE FROM step_runs WHERE run_id = ?", (old_id,))
                conn.execute("DELETE FROM workflow_runs WHERE run_id = ?", (old_id,))
            columns = ", ".join(record)
            placeholders = ", ".join("?" for _ in record)
            conn.execute(
                f"INSERT INTO workflow_runs ({columns}) VALUES ({placeholders})",
                tuple(record.values()),
            )

    def save_run(self, run: WorkflowRun) -> None:
        if run.status not in RUN_STATUSES:
            raise ValueError(f"invalid workflow status: {run.status}")
        record = run.to_record()
        update_cols = [key for key in record if key != "run_id"]
        assignments = ", ".join(f"{key} = ?" for key in update_cols)
        with closing(self._connect()) as conn, conn:
            cur = conn.execute(
                f"UPDATE workflow_runs SET {assignments} WHERE run_id = ?",
                tuple(record[key] for key in update_cols) + (run.run_id,),
            )
            if cur.rowcount == 0:
                raise KeyError(f"workflow run not found: {run.run_id}")

    def latest_run(self, scope_id: str, *, owner: str | None = None) -> WorkflowRun | None:
        sql = "SELECT * FROM workflow_runs WHERE scope_id = ?"
        params: list[Any] = [scope_id]
        if owner is not None:
            sql += " AND owner = ?"
            params.append(owner)
        sql += " ORDER BY updated_at DESC, created_at DESC LIMIT 1"
        with closing(self._connect()) as conn, conn:
            row = conn.execute(sql, params).fetchone()
        return WorkflowRun.from_record(row) if row is not None else None

    def get_run(self, run_id: str) -> WorkflowRun | None:
        with closing(self._connect()) as conn, conn:
            row = conn.execute("SELECT * FROM workflow_runs WHERE run_id = ?", (run_id,)).fetchone()
        return WorkflowRun.from_record(row) if row is not None else None

    def delete_scope(self, scope_id: str) -> None:
        with closing(self._connect()) as conn, conn:
            run_ids = [row["run_id"] for row in conn.execute(
                "SELECT run_id FROM workflow_runs WHERE scope_id = ?", (scope_id,)
            )]
            for run_id in run_ids:
                conn.execute("DELETE FROM workflow_events WHERE run_id = ?", (run_id,))
                conn.execute("DELETE FROM step_runs WHERE run_id = ?", (run_id,))
            conn.execute("DELETE FROM workflow_runs WHERE scope_id = ?", (scope_id,))

    def append_event(
        self,
        run_id: str,
        event_type: str,
        actor: str,
        *,
        idempotency_key: str,
        payload_ref: str | None = None,
        step_run_id: str | None = None,
    ) -> str:
        payload_hash = _sha256(payload_ref or "")
        with closing(self._connect()) as conn, conn:
            existing = conn.execute(
                "SELECT event_id FROM workflow_events WHERE run_id = ? AND idempotency_key = ?",
                (run_id, idempotency_key),
            ).fetchone()
            if existing is not None:
                return str(existing["event_id"])
            row = conn.execute(
                "SELECT COALESCE(MAX(seq), 0) AS seq FROM workflow_events WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            seq = int(row["seq"] or 0) + 1
            event_id = "evt_" + uuid.uuid4().hex[:16]
            conn.execute(
                "INSERT INTO workflow_events "
                "(event_id, run_id, seq, step_run_id, type, actor, idempotency_key, payload_hash, payload_ref, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (event_id, run_id, seq, step_run_id, event_type, actor,
                 idempotency_key, payload_hash, payload_ref, _now_iso()),
            )
        return event_id

    def list_events(self, run_id: str, limit: int | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM workflow_events WHERE run_id = ? ORDER BY seq"
        params: list[Any] = [run_id]
        if limit is not None:
            sql += " LIMIT ?"
            params.append(max(1, int(limit)))
        with closing(self._connect()) as conn, conn:
            rows = [dict(row) for row in conn.execute(sql, params)]
        return rows

    def upsert_step(self, step: dict[str, Any]) -> None:
        status = str(step.get("status") or "running")
        if status not in STEP_STATUSES:
            raise ValueError(f"invalid step status: {status}")
        metadata = step.get("metadata_json")
        if not isinstance(metadata, str):
            metadata = json.dumps(metadata or {}, ensure_ascii=False, sort_keys=True)
        record = {
            "step_run_id": str(step["step_run_id"]),
            "run_id": str(step["run_id"]),
            "step_id": str(step.get("step_id") or "step"),
            "node_type": str(step.get("node_type") or "agent"),
            "attempt": int(step.get("attempt") or 1),
            "status": status,
            "decision_id": step.get("decision_id"),
            "job_id": step.get("job_id"),
            "idempotency_key": str(step.get("idempotency_key") or step["step_run_id"]),
            "input_hash": step.get("input_hash"),
            "output_hash": step.get("output_hash"),
            "result_ref": step.get("result_ref"),
            "error_class": step.get("error_class"),
            "metadata_json": metadata,
            "started_at": step.get("started_at"),
            "finished_at": step.get("finished_at"),
        }
        columns = ", ".join(record)
        placeholders = ", ".join("?" for _ in record)
        updates = ", ".join(f"{key} = excluded.{key}" for key in record if key != "step_run_id")
        with closing(self._connect()) as conn, conn:
            conn.execute(
                f"INSERT INTO step_runs ({columns}) VALUES ({placeholders}) "
                f"ON CONFLICT(step_run_id) DO UPDATE SET {updates}",
                tuple(record.values()),
            )

    def list_steps(self, run_id: str) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn, conn:
            rows = [dict(row) for row in conn.execute(
                "SELECT * FROM step_runs WHERE run_id = ? ORDER BY started_at, step_run_id",
                (run_id,),
            )]
        return rows

    def dump_all(self) -> dict[str, list[dict[str, Any]]]:
        """诊断/测试用只读导出；不隐藏任何已持久化字段。"""
        with closing(self._connect()) as conn, conn:
            runs = [dict(row) for row in conn.execute("SELECT * FROM workflow_runs")]
            steps = [dict(row) for row in conn.execute("SELECT * FROM step_runs")]
            events = [dict(row) for row in conn.execute("SELECT * FROM workflow_events ORDER BY run_id, seq")]
        return {"runs": runs, "steps": steps, "events": events}
