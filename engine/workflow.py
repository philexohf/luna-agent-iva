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
import os
import sqlite3
import threading
import time
import uuid
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

RUN_STATUSES = frozenset({
    "running", "waiting_approval", "waiting_job", "paused", "uncertain", "cancelled", "finished",
})
STEP_STATUSES = frozenset({
    "running", "waiting_approval", "waiting_job", "paused", "succeeded", "failed", "cancelled",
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


@contextmanager
def exclusive_run(path: Path):
    """Coordinate CLI and web workers. OS releases the lock on process exit."""
    with path.open("a+b") as stream:
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield False
            return
        yield True


class WorkflowStore:
    """SQLite 持久化；每次操作使用独立连接，便于 CLI/Web 多进程协作。"""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._local = threading.local()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    @contextmanager
    def transaction(self):
        """Share a single SQLite transaction across a state transition on this thread."""
        if getattr(self._local, "connection", None) is not None:
            raise RuntimeError("nested workflow transaction")
        with self._write() as conn:
            self._local.connection = conn
            try:
                yield
            finally:
                del self._local.connection

    @contextmanager
    def _read(self):
        conn = getattr(self._local, "connection", None)
        if conn is not None:
            yield conn
        else:
            with closing(self._connect()) as conn:
                yield conn

    @contextmanager
    def _write(self):
        """Serialize writes in-process and take an immediate SQLite write lock across processes."""
        active = getattr(self._local, "connection", None)
        if active is not None:
            yield active
            return
        with self._lock:
            with closing(self._connect()) as conn:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    yield conn
                except BaseException:
                    conn.rollback()
                    raise
                else:
                    conn.commit()

    def _init_schema(self) -> None:
        with self._read() as conn:
            conn.executescript(_SCHEMA)

    def create_run(self, run: WorkflowRun) -> None:
        if run.status not in RUN_STATUSES:
            raise ValueError(f"invalid workflow status: {run.status}")
        record = run.to_record()
        with self._write() as conn:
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
        with self._write() as conn:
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
        with self._read() as conn:
            row = conn.execute(sql, params).fetchone()
        return WorkflowRun.from_record(row) if row is not None else None

    def get_run(self, run_id: str) -> WorkflowRun | None:
        with self._read() as conn:
            row = conn.execute("SELECT * FROM workflow_runs WHERE run_id = ?", (run_id,)).fetchone()
        return WorkflowRun.from_record(row) if row is not None else None

    def delete_scope(self, scope_id: str) -> None:
        with self._write() as conn:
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
        with self._write() as conn:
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
        with self._read() as conn:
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
        with self._write() as conn:
            conn.execute(
                f"INSERT INTO step_runs ({columns}) VALUES ({placeholders}) "
                f"ON CONFLICT(step_run_id) DO UPDATE SET {updates}",
                tuple(record.values()),
            )

    def list_steps(self, run_id: str) -> list[dict[str, Any]]:
        with self._read() as conn:
            rows = [dict(row) for row in conn.execute(
                "SELECT * FROM step_runs WHERE run_id = ? ORDER BY started_at, step_run_id",
                (run_id,),
            )]
        return rows

    def dump_all(self) -> dict[str, list[dict[str, Any]]]:
        """诊断/测试用只读导出；不隐藏任何已持久化字段。"""
        with self._read() as conn:
            runs = [dict(row) for row in conn.execute("SELECT * FROM workflow_runs")]
            steps = [dict(row) for row in conn.execute("SELECT * FROM step_runs")]
            events = [dict(row) for row in conn.execute("SELECT * FROM workflow_events ORDER BY run_id, seq")]
        return {"runs": runs, "steps": steps, "events": events}


NODE_TYPES = frozenset({"agent", "task", "decision", "wait_approval", "end"})


@dataclass(frozen=True)
class WorkflowNode:
    """One host-reviewed node. `config` is opaque to the engine."""

    id: str
    type: str
    next: str | None = None
    handler: str = ""
    branches: dict[str, str] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "type": self.type, "next": self.next, "handler": self.handler,
            "branches": dict(self.branches), "config": self.config,
        }


@dataclass(frozen=True)
class WorkflowDefinition:
    key: str
    version: str
    entry: str
    nodes: dict[str, WorkflowNode]

    def __post_init__(self) -> None:
        if not self.key or not self.version or not self.entry:
            raise ValueError("workflow definition requires key/version/entry")
        if not self.nodes:
            raise ValueError("workflow definition requires nodes")
        if self.entry not in self.nodes:
            raise ValueError(f"entry node not found: {self.entry}")
        for node in self.nodes.values():
            if node.type not in NODE_TYPES:
                raise ValueError(f"unsupported node type: {node.type}")
            if node.id != node.id.strip() or not node.id:
                raise ValueError("invalid node id")
            if node.type == "end":
                if node.next is not None or node.branches:
                    raise ValueError(f"end node cannot have transitions: {node.id}")
                continue
            if node.type == "decision":
                if not node.handler or not node.branches:
                    raise ValueError(f"decision node requires handler and branches: {node.id}")
                targets = list(node.branches.values())
                if node.next:
                    targets.append(node.next)
            else:
                if node.type == "wait_approval":
                    targets = [node.next] if node.next else []
                else:
                    if not node.handler:
                        raise ValueError(f"node requires handler: {node.id}")
                    targets = [node.next] if node.next else []
            for target in targets:
                if target not in self.nodes:
                    raise ValueError(f"node {node.id} references missing node {target}")

    @property
    def definition_hash(self) -> str:
        payload = {
            "key": self.key, "version": self.version, "entry": self.entry,
            "nodes": [self.nodes[nid].to_dict() for nid in sorted(self.nodes)],
        }
        return _sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True))


class WorkflowRuntime:
    """Minimal durable node executor: agent/task/decision/wait_approval/end.

    Handlers are host-supplied callables receiving a context dict and returning
    a dict with `status` (`succeeded` / `waiting_job` / `failed`) and optional
    `output`, `job_id`, `result_ref`, `error_class`, `branch`.
    """

    def __init__(
        self,
        store: WorkflowStore,
        definition: WorkflowDefinition,
        handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] | None = None,
    ):
        self.store = store
        self.definition = definition
        self.handlers = dict(handlers or {})

    def create(self, owner: str, scope_id: str, *, metadata: dict[str, Any] | None = None) -> WorkflowRun:
        run = WorkflowRun(
            run_id="wf_" + uuid.uuid4().hex[:12],
            owner=str(owner),
            scope_id=str(scope_id),
            workflow_key=self.definition.key,
            workflow_version=self.definition.version,
            definition_hash=self.definition.definition_hash,
            status="running",
            current_step_id=self.definition.entry,
            metadata=dict(metadata or {}),
        )
        with self.store.transaction():
            self.store.create_run(run)
            self.store.append_event(
                run.run_id, "run.created", "system",
                idempotency_key=f"created:{run.run_id}",
                payload_ref=json.dumps({
                    "workflow_key": run.workflow_key, "workflow_version": run.workflow_version,
                    "definition_hash": run.definition_hash,
                }, ensure_ascii=False, sort_keys=True),
            )
        return run

    def _step_id(self, run_id: str, step_id: str, attempt: int = 1) -> str:
        return f"{run_id}:{step_id}:{attempt}"

    def _step(self, run_id: str, step_id: str) -> dict[str, Any] | None:
        for step in self.store.list_steps(run_id):
            if step["step_id"] == step_id:
                return step
        return None

    def _append_step_event(self, run_id: str, step_id: str, event_type: str,
                           key: str, payload: dict[str, Any] | None = None) -> str:
        return self.store.append_event(
            run_id, event_type, "system",
            idempotency_key=key,
            payload_ref=json.dumps(payload or {}, ensure_ascii=False, sort_keys=True),
            step_run_id=step_id,
        )

    def _save(self, run: WorkflowRun) -> None:
        run.updated_at = _now_iso()
        if run.status in ("cancelled", "finished") and run.finished_at is None:
            run.finished_at = run.updated_at
        self.store.save_run(run)

    def _context(self, run: WorkflowRun, node: WorkflowNode, step: dict[str, Any] | None) -> dict[str, Any]:
        return {
            "run_id": run.run_id,
            "owner": run.owner,
            "scope_id": run.scope_id,
            "definition_key": self.definition.key,
            "node_id": node.id,
            "node_config": dict(node.config),
            "metadata": dict(run.metadata),
            "outputs": dict(run.projection.get("outputs") or {}),
            "job_id": step.get("job_id") if step else None,
            "resumed": step is not None and step.get("status") == "waiting_job",
        }

    def _finish(self, run: WorkflowRun, reason: str = "end") -> None:
        run.status = "finished"
        run.pause_reason = None
        run.current_step_id = None
        self._save(run)
        self.store.append_event(
            run.run_id, "run.finished", "system",
            idempotency_key=f"finished:{run.run_id}",
            payload_ref=json.dumps({"reason": reason}, ensure_ascii=False),
        )

    def _fail(self, run: WorkflowRun, step_id: str, node_id: str, error_class: str,
              error: str, *, retryable: bool = False) -> WorkflowRun:
        step = self._step(run.run_id, node_id)
        if step is not None:
            step.update({
                "status": "failed", "error_class": error_class,
                "finished_at": _now_iso(),
            })
            self.store.upsert_step(step)
        run.status = "uncertain" if error_class == "uncertain" else "paused"
        run.pause_reason = error_class
        run.current_step_id = node_id
        self._save(run)
        self.store.append_event(
            run.run_id, "failure.recorded", "system",
            idempotency_key=f"failure:{run.run_id}:{node_id}:{error_class}:{uuid.uuid4().hex[:8]}",
            payload_ref=json.dumps({"node": node_id, "error_class": error_class, "error": error[:300]},
                                   ensure_ascii=False, sort_keys=True),
            step_run_id=step_id,
        )
        return run

    def _transition(self, run: WorkflowRun, step_id: str, node: WorkflowNode,
                    target: str | None) -> WorkflowRun | None:
        self._append_step_event(run.run_id, step_id, "step.ended",
                                key=f"step-end:{run.run_id}:{node.id}:{uuid.uuid4().hex[:8]}",
                                payload={"step_id": node.id, "target": target})
        if target is None:
            self._finish(run)
            return run
        if target not in self.definition.nodes:
            return self._fail(run, step_id, node.id, "execution", f"missing next node: {target}")
        run.current_step_id = target
        run.status = "running"
        run.pause_reason = None
        self._save(run)
        return None

    def advance(self, run_id: str) -> WorkflowRun:
        """Continue a run until terminal, waiting, or paused."""
        path = self.store.db_path
        lock = path.with_name(f"{path.name}.{_sha256(run_id)}.lock")
        with exclusive_run(lock) as acquired:
            if not acquired:
                return self._checked_run(run_id)
            return self._advance(run_id)

    def _checked_run(self, run_id: str) -> WorkflowRun:
        run = self.store.get_run(run_id)
        if run is None:
            raise KeyError(f"workflow run not found: {run_id}")
        if (run.workflow_key != self.definition.key
                or run.workflow_version != self.definition.version
                or run.definition_hash != self.definition.definition_hash):
            raise ValueError("workflow definition does not match persisted run")
        return run

    def _advance(self, run_id: str) -> WorkflowRun:
        for _ in range(100):
            with self.store.transaction():
                run = self._checked_run(run_id)
                if run.status not in ("running", "waiting_job", "waiting_approval"):
                    return run
                node_id = run.current_step_id
                if not node_id or node_id not in self.definition.nodes:
                    return self._fail(run, self._step_id(run_id, node_id or "unknown"), node_id or "unknown",
                                      "execution", "invalid current node")
                node = self.definition.nodes[node_id]
                step_id = self._step_id(run_id, node_id)
                if node.type == "end":
                    existing = self._step(run_id, node_id)
                    if existing is None:
                        self.store.upsert_step({
                            "step_run_id": step_id, "run_id": run.run_id, "step_id": node_id,
                            "node_type": "end", "status": "succeeded", "idempotency_key": step_id,
                            "started_at": _now_iso(), "finished_at": _now_iso(),
                        })
                        self._append_step_event(run.run_id, step_id, "step.started",
                                                key=f"step-start:{run.run_id}:{node_id}:1",
                                                payload={"step_id": node_id, "node_type": "end"})
                        self._append_step_event(run.run_id, step_id, "step.ended",
                                                key=f"step-end:{run.run_id}:{node_id}",
                                                payload={"step_id": node_id})
                    self._finish(run)
                    return run
                if node.type == "wait_approval":
                    return self._enter_wait_approval(run, node)
                step = self._step(run_id, node_id)
                if step is not None and step["status"] != "waiting_job":
                    # A prior worker disappeared after dispatch or before committing its result.
                    return self._fail(run, step_id, node_id, "uncertain", "incomplete step checkpoint")
                if step is None:
                    step = {
                        "step_run_id": step_id, "run_id": run.run_id, "step_id": node_id,
                        "node_type": node.type, "attempt": 1, "status": "running",
                        "idempotency_key": step_id, "metadata_json": {"node": node_id},
                        "started_at": _now_iso(),
                    }
                    self.store.upsert_step(step)
                    self._append_step_event(run.run_id, step_id, "step.started",
                                            key=f"step-start:{run.run_id}:{node_id}:1",
                                            payload={"step_id": node_id, "node_type": node.type})

            # Do not hold the database write lock while a handler runs.
            handler = self.handlers.get(node.handler)
            try:
                if handler is None:
                    raw = {"status": "failed", "error": f"missing handler: {node.handler}"}
                else:
                    raw = handler(self._context(run, node, step))
            except Exception as exc:
                raw = {"status": "failed", "error_class": "uncertain",
                       "error": f"{type(exc).__name__}: {exc}"}
            with self.store.transaction():
                current = self._checked_run(run_id)
                if current.status != run.status or current.current_step_id != node_id:
                    return current
                if not isinstance(raw, dict):
                    return self._fail(run, step_id, node_id, "execution", "handler returned non-object")
                outcome = str(raw.get("status") or "succeeded")
                output = raw.get("output")
                outputs = dict(run.projection.get("outputs") or {})
                if output is not None:
                    outputs[node_id] = output
                    run.projection["outputs"] = outputs
                if outcome == "waiting_job":
                    job_id = raw.get("job_id")
                    if not isinstance(job_id, str) or not job_id:
                        return self._fail(run, step_id, node_id, "execution", "waiting_job requires job_id")
                    step.update({"status": "waiting_job", "job_id": job_id,
                                 "result_ref": raw.get("result_ref")})
                    self.store.upsert_step(step)
                    run.status = "waiting_job"
                    run.pause_reason = None
                    self._save(run)
                    self.store.append_event(
                        run.run_id, "job.submitted", "system",
                        idempotency_key=f"job-submitted:{run.run_id}:{node_id}:{job_id}",
                        payload_ref=json.dumps({"node": node_id, "job_id": job_id}, ensure_ascii=False),
                        step_run_id=step_id,
                    )
                    return run
                if outcome == "failed":
                    return self._fail(run, step_id, node_id, str(raw.get("error_class") or "execution"),
                                      str(raw.get("error") or "node failed"))
                if outcome != "succeeded":
                    return self._fail(run, step_id, node_id, "execution", f"unknown handler status: {outcome}")
                step.update({
                    "status": "succeeded",
                    "result_ref": raw.get("result_ref"),
                    "output_hash": _sha256(json.dumps(output, ensure_ascii=False, sort_keys=True))
                    if output is not None else None,
                    "finished_at": _now_iso(),
                })
                self.store.upsert_step(step)
                if node.type == "decision":
                    branch = str(raw.get("branch") or "")
                    target = node.branches.get(branch) or node.next
                    if target is None:
                        return self._fail(run, step_id, node_id, "evidence", f"unknown decision branch: {branch}")
                else:
                    target = node.next
                transitioned = self._transition(run, step_id, node, target)
                if transitioned is not None:
                    return transitioned
        with self.store.transaction():
            run = self._checked_run(run_id)
            if run.status != "running":
                return run
            return self._fail(run, self._step_id(run_id, "loop"), "loop", "execution", "workflow loop exceeded")

    def _enter_wait_approval(self, run: WorkflowRun, node: WorkflowNode) -> WorkflowRun:
        step_id = self._step_id(run.run_id, node.id)
        step = self._step(run.run_id, node.id)
        if (run.status == "waiting_approval" and run.projection.get("pending_approval")
                and step and step.get("status") == "waiting_approval"):
            return run
        if step is None:
            step = {
                "step_run_id": step_id, "run_id": run.run_id, "step_id": node.id,
                "node_type": "wait_approval", "attempt": 1, "status": "waiting_approval",
                "idempotency_key": step_id, "metadata_json": {"node": node.id},
                "started_at": _now_iso(),
            }
            self.store.upsert_step(step)
            self._append_step_event(run.run_id, step_id, "step.started",
                                    key=f"step-start:{run.run_id}:{node.id}:1",
                                    payload={"step_id": node.id, "node_type": "wait_approval"})
        else:
            step.update({"status": "waiting_approval"})
            self.store.upsert_step(step)
        run.projection["pending_approval"] = {"node": node.id, "request": node.config}
        run.status = "waiting_approval"
        run.pause_reason = None
        run.current_step_id = node.id
        self._save(run)
        self.store.append_event(
            run.run_id, "approval.requested", "system",
            idempotency_key=f"approval-requested:{run.run_id}:{node.id}:1",
            payload_ref=json.dumps({"node": node.id, "request": node.config}, ensure_ascii=False, sort_keys=True),
            step_run_id=step_id,
        )
        return run

    def resolve_approval(self, run_id: str, approved: bool, *, actor: str = "user",
                         reason: str = "") -> WorkflowRun:
        if type(approved) is not bool:
            raise ValueError("approval requires a boolean")
        with self.store.transaction():
            run = self._checked_run(run_id)
            if run.status != "waiting_approval" or not run.current_step_id:
                raise ValueError("workflow is not waiting for approval")
            node = self.definition.nodes.get(run.current_step_id)
            if node is None or node.type != "wait_approval":
                raise ValueError("current node is not wait_approval")
            step_id = self._step_id(run.run_id, node.id)
            step = self._step(run.run_id, node.id) or {
                "step_run_id": step_id, "run_id": run.run_id, "step_id": node.id,
                "node_type": "wait_approval", "attempt": 1, "idempotency_key": step_id,
                "started_at": _now_iso(),
            }
            self.store.append_event(
                run.run_id, "approval.resolved", actor,
                idempotency_key=f"approval-resolved:{run.run_id}:{node.id}:1",
                payload_ref=json.dumps({"node": node.id, "approved": approved, "reason": reason},
                                       ensure_ascii=False, sort_keys=True),
                step_run_id=step_id,
            )
            run.projection.pop("pending_approval", None)
            if approved:
                step.update({"status": "succeeded", "finished_at": _now_iso()})
                self.store.upsert_step(step)
                self._append_step_event(run.run_id, step_id, "step.ended",
                                        key=f"step-end:{run.run_id}:{node.id}",
                                        payload={"step_id": node.id, "approved": True})
                if node.next is None:
                    self._finish(run)
                else:
                    run.current_step_id = node.next
                    run.status = "running"
                    run.pause_reason = None
                    self._save(run)
            else:
                step.update({"status": "failed", "error_class": "denied", "finished_at": _now_iso()})
                self.store.upsert_step(step)
                run.status = "paused"
                run.pause_reason = "denied"
                run.current_step_id = node.id
                self._save(run)
            return run

    def cancel(self, run_id: str, *, actor: str = "user", reason: str = "") -> WorkflowRun:
        with self.store.transaction():
            run = self.store.get_run(run_id)
            if run is None:
                raise KeyError(f"workflow run not found: {run_id}")
            if run.status in ("cancelled", "finished"):
                return run
            previous = run.status
            node_id = run.current_step_id
            step_id = self._step_id(run.run_id, node_id or "cancelled")
            if node_id:
                step = self._step(run.run_id, node_id)
                if step is not None and step.get("status") not in ("succeeded", "failed", "cancelled"):
                    step.update({"status": "cancelled", "error_class": "cancelled", "finished_at": _now_iso()})
                    self.store.upsert_step(step)
                    self._append_step_event(run.run_id, step_id, "step.ended",
                                            key=f"step-end:{run.run_id}:{node_id}:cancelled",
                                            payload={"step_id": node_id, "reason": "cancelled"})
            run.status = "cancelled"
            run.pause_reason = reason or None
            self._save(run)
            self.store.append_event(
                run.run_id, "run.state_changed", actor,
                idempotency_key=f"cancelled:{run.run_id}:{uuid.uuid4().hex[:8]}",
                payload_ref=json.dumps({"from": previous, "to": "cancelled", "reason": reason}, ensure_ascii=False),
                step_run_id=step_id,
            )
            return run
