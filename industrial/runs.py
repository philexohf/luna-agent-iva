"""执行记录：确定性视觉试跑的证据库。判定与报告只读这里。"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator

from .project import ProjectStore
from .util import atomic_write_json, now_iso, read_json, safe_segment, stable_hash

RUN_STATUS = ("queued", "running", "succeeded", "failed", "cancelled")


def inspection_scope(spec):
    """Match acquisition and judgement conditions without copying private config into chat."""
    return stable_hash({k: spec.get(k) for k in
                        ("workpiece", "defect_types", "judgement", "camera", "lighting")})


@dataclass
class RunRecord:
    id: str
    project_id: str
    owner: str
    solution_id: str | None
    solution_version: int | None
    spec_hash: str
    model_id: str
    model_hash: str
    input_hash: str
    input_manifest: list[dict[str, Any]]
    params: dict[str, Any]
    device: str
    status: str = "queued"
    results: list[dict[str, Any]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    started_at: str = field(default_factory=now_iso)
    finished_at: str | None = None
    seed: int | None = None
    scope_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RunRecord":
        return cls(
            id=str(data["id"]),
            scope_hash=str(data.get("scope_hash", "")),
            project_id=str(data["project_id"]),
            owner=str(data.get("owner", "default")),
            solution_id=data.get("solution_id"),
            solution_version=data.get("solution_version"),
            spec_hash=str(data.get("spec_hash", "")),
            model_id=str(data.get("model_id", "")),
            model_hash=str(data.get("model_hash", "")),
            input_hash=str(data.get("input_hash", "")),
            input_manifest=list(data.get("input_manifest") or []),
            params=dict(data.get("params") or {}),
            device=str(data.get("device", "cpu")),
            status=str(data.get("status", "queued")),
            results=list(data.get("results") or []),
            metrics=dict(data.get("metrics") or {}),
            error=data.get("error"),
            started_at=str(data.get("started_at", now_iso())),
            finished_at=data.get("finished_at"),
            seed=data.get("seed"),
        )


class RunStore:
    def __init__(self, projects: ProjectStore):
        self.projects = projects

    def _runs_dir(self, project_id: str) -> Path:
        path = self.projects.base_dir / "projects" / safe_segment(project_id, "project_id") / "runs"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _path(self, project_id: str, run_id: str) -> Path:
        return self._runs_dir(project_id) / f"{safe_segment(run_id, 'run_id')}.json"

    def _load(self, project_id: str, run_id: str, user_id: str) -> RunRecord:
        self.projects.get(project_id, owner=user_id)
        data = read_json(self._path(project_id, run_id))
        if not isinstance(data, dict):
            raise KeyError(f"执行记录不存在: {run_id}")
        record = RunRecord.from_dict(data)
        if record.owner != str(user_id):
            raise KeyError(f"执行记录不存在: {run_id}")
        return record

    def _save(self, record: RunRecord) -> None:
        atomic_write_json(self._path(record.project_id, record.id), record.to_dict())

    def create_pending(
        self,
        project_id: str,
        meta: dict[str, Any],
        *,
        user_id: str = "default",
    ) -> str:
        project = self.projects.get(project_id, owner=user_id)
        run_id = f"run_{uuid.uuid4().hex[:12]}"
        record = RunRecord(
            id=run_id,
            project_id=project_id,
            owner=user_id,
            scope_hash=inspection_scope(project.spec),
            solution_id=meta.get("solution_id"),
            solution_version=meta.get("solution_version"),
            spec_hash=str(meta.get("spec_hash", "")),
            model_id=str(meta.get("model_id", "")),
            model_hash=str(meta.get("model_hash", "")),
            input_hash=str(meta.get("input_hash", "")),
            input_manifest=list(meta.get("input_manifest") or []),
            params=dict(meta.get("params") or {}),
            device=str(meta.get("device", "cpu")),
            status="queued",
            seed=meta.get("seed"),
        )
        self._save(record)
        self.projects.trace(project_id, "run.create", run_id, owner=user_id)
        return run_id

    def set_running(self, project_id: str, run_id: str, *, user_id: str = "default") -> RunRecord:
        record = self._load(project_id, run_id, user_id)
        if record.status != "queued":
            raise ValueError(f"参数错误: 执行记录状态不允许开始运行: {record.status}")
        record.status = "running"
        self._save(record)
        return record

    def finish(
        self,
        project_id: str,
        run_id: str,
        results: list[dict[str, Any]],
        metrics: dict[str, Any] | None = None,
        *,
        user_id: str = "default",
    ) -> RunRecord:
        record = self._load(project_id, run_id, user_id)
        if record.status not in ("queued", "running"):
            raise ValueError(f"参数错误: 执行记录已结束: {record.status}")
        record.results = list(results)
        record.metrics = dict(metrics or {})
        record.status = "succeeded"
        record.finished_at = now_iso()
        self._save(record)
        self.projects.trace(project_id, "run.finish", run_id, owner=user_id)
        return record

    def fail(
        self,
        project_id: str,
        run_id: str,
        error: str,
        *,
        status: str = "failed",
        user_id: str = "default",
    ) -> RunRecord:
        if status not in ("failed", "cancelled"):
            raise ValueError("参数错误: status 只支持 failed / cancelled")
        record = self._load(project_id, run_id, user_id)
        if record.status not in ("queued", "running"):
            raise ValueError(f"参数错误: 执行记录已结束: {record.status}")
        record.status = status
        record.error = str(error)
        record.finished_at = now_iso()
        self._save(record)
        self.projects.trace(project_id, f"run.{status}", run_id, owner=user_id)
        return record

    def get(self, run_id: str, *, user_id: str = "default") -> RunRecord:
        for project in self.projects.list(owner=user_id):
            path = self._path(project.id, run_id)
            data = read_json(path)
            if isinstance(data, dict):
                record = RunRecord.from_dict(data)
                if record.owner == str(user_id):
                    return record
        raise KeyError(f"执行记录不存在: {run_id}")

    def iter_recent(self, project_id: str, *, user_id: str = "default", limit: int | None = None) -> Iterator[RunRecord]:
        self.projects.get(project_id, owner=user_id)
        files = sorted(self._runs_dir(project_id).glob("*.json"), key=lambda p: p.stat().st_mtime)
        for path in reversed(files if limit is None else files[-int(limit):]):
            data = read_json(path)
            if isinstance(data, dict):
                record = RunRecord.from_dict(data)
                if record.owner == str(user_id):
                    yield record

    def list(self, project_id: str, *, user_id: str = "default", limit: int = 50) -> list[RunRecord]:
        return list(self.iter_recent(project_id, user_id=user_id, limit=limit))

    def by_solution(
        self,
        project_id: str,
        solution_id: str,
        *,
        user_id: str = "default",
        limit: int = 50,
    ) -> list[RunRecord]:
        return [
            item
            for item in self.list(project_id, user_id=user_id, limit=limit)
            if item.solution_id == solution_id
        ]
