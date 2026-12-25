"""通用异步任务管理器：提交、进度、取消、超时状态与可选落盘。

领域无关：任务函数接收 JobContext，自行检查 ctx.cancel_event 并调用 ctx.update()。
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

JOB_STATUS = ("queued", "running", "succeeded", "failed", "cancelled")


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def atomic_write_json(path: str | os.PathLike[str], data: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(target.parent), prefix=".job_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=True)
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def read_json(path: str | os.PathLike[str]) -> Any:
    p = Path(path)
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


@dataclass
class Job:
    id: str
    owner: str
    kind: str
    status: str = "queued"
    progress: float = 0.0
    message: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    result: Any = None
    error: str | None = None
    created_at: str = field(default_factory=now_iso)
    started_at: str | None = None
    finished_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Job":
        return cls(
            id=str(data["id"]),
            owner=str(data.get("owner", "default")),
            kind=str(data.get("kind", "")),
            status=str(data.get("status", "queued")),
            progress=float(data.get("progress", 0.0) or 0.0),
            message=str(data.get("message", "") or ""),
            metadata=dict(data.get("metadata") or {}),
            result=data.get("result"),
            error=data.get("error"),
            created_at=str(data.get("created_at", now_iso())),
            started_at=data.get("started_at"),
            finished_at=data.get("finished_at"),
        )


class JobContext:
    def __init__(self, manager: "JobManager", job_id: str, cancel_event: threading.Event):
        self._manager = manager
        self.job_id = job_id
        self.cancel_event = cancel_event

    def update(self, progress: float | None = None, message: str | None = None) -> None:
        self._manager._update(self.job_id, progress=progress, message=message)


class JobManager:
    def __init__(
        self,
        *,
        max_workers: int = 2,
        state_dir: str | Path | None = None,
        event_callback: Callable[[str, Job], None] | None = None,
        max_history: int = 200,
    ):
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}
        self._cancels: dict[str, threading.Event] = {}
        self._executor = ThreadPoolExecutor(max_workers=max(1, int(max_workers)), thread_name_prefix="luna-job")
        self._state_dir = Path(state_dir).resolve() if state_dir else None
        self._event_callback = event_callback
        self._max_history = max(1, int(max_history))
        if self._state_dir is not None:
            self._load_existing()

    def _jobs_dir(self) -> Path | None:
        if self._state_dir is None:
            return None
        path = self._state_dir / "jobs"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _save(self, job: Job) -> None:
        path = self._jobs_dir()
        if path is None:
            return
        try:
            atomic_write_json(path / f"{job.id}.json", job.to_dict())
        except Exception:  # noqa: BLE001 - 落盘失败不阻断任务
            pass

    def _load_existing(self) -> None:
        path = self._jobs_dir()
        if path is None:
            return
        for file in sorted(path.glob("*.json")):
            data = read_json(file)
            if not isinstance(data, dict):
                continue
            try:
                job = Job.from_dict(data)
            except (KeyError, TypeError, ValueError):
                continue
            if job.status in ("queued", "running"):
                job.status = "failed"
                job.error = "进程重启，任务中断"
                job.finished_at = now_iso()
                self._save(job)
            self._jobs[job.id] = job

    def _emit(self, event: str, job: Job) -> None:
        if self._event_callback is None:
            return
        try:
            self._event_callback(event, job)
        except Exception:  # noqa: BLE001
            pass

    def submit(
        self,
        fn: Callable[[JobContext], Any],
        *,
        owner: str = "default",
        kind: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> Job:
        job = Job(id=f"job_{uuid.uuid4().hex[:12]}", owner=str(owner), kind=str(kind), metadata=dict(metadata or {}))
        cancel = threading.Event()
        with self._lock:
            self._jobs[job.id] = job
            self._cancels[job.id] = cancel
            self._trim_locked()
        self._save(job)
        self._emit("job.created", job)
        self._executor.submit(self._run, job.id, fn)
        return job

    def _trim_locked(self) -> None:
        if len(self._jobs) <= self._max_history:
            return
        finished = [j for j in self._jobs.values() if j.status in ("succeeded", "failed", "cancelled")]
        finished.sort(key=lambda j: j.finished_at or j.created_at)
        for job in finished[: len(self._jobs) - self._max_history]:
            self._jobs.pop(job.id, None)
            self._cancels.pop(job.id, None)

    def _run(self, job_id: str, fn: Callable[[JobContext], Any]) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            cancel = self._cancels.get(job_id)
            if job is None or cancel is None:
                return
            if cancel.is_set():
                job.status = "cancelled"
                job.finished_at = now_iso()
                self._save(job)
                self._emit("job.cancelled", job)
                return
            job.status = "running"
            job.started_at = now_iso()
            job.message = "running"
        self._save(job)
        self._emit("job.started", job)
        ctx = JobContext(self, job_id, cancel)
        try:
            result = fn(ctx)
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                job = self._jobs.get(job_id)
                if job is None:
                    return
                if cancel.is_set():
                    job.status = "cancelled"
                    job.error = "任务已取消"
                else:
                    job.status = "failed"
                    job.error = f"{type(exc).__name__}: {exc}"
                job.finished_at = now_iso()
            self._save(job)
            self._emit(f"job.{job.status}", job)
            return
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            if cancel.is_set():
                job.status = "cancelled"
                job.error = "任务已取消"
            else:
                job.status = "succeeded"
                job.progress = 1.0
                job.result = result
                job.message = "done"
            job.finished_at = now_iso()
        self._save(job)
        self._emit(f"job.{job.status}", job)

    def _update(self, job_id: str, *, progress: float | None = None, message: str | None = None) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status not in ("queued", "running"):
                return
            if progress is not None:
                try:
                    job.progress = max(0.0, min(1.0, float(progress)))
                except (TypeError, ValueError):
                    pass
            if message is not None:
                job.message = str(message)
        self._save(job)

    def get(self, job_id: str, *, owner: str | None = None) -> Job:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or (owner is not None and job.owner != str(owner)):
                raise KeyError(f"任务不存在: {job_id}")
            return Job.from_dict(job.to_dict())

    def list(self, *, owner: str | None = None, kind: str | None = None, limit: int = 50) -> list[Job]:
        with self._lock:
            items = [
                Job.from_dict(job.to_dict())
                for job in self._jobs.values()
                if (owner is None or job.owner == str(owner)) and (kind is None or job.kind == kind)
            ]
        items.sort(key=lambda j: j.created_at + j.id, reverse=True)
        return items[: max(1, int(limit))]

    def cancel(self, job_id: str, *, owner: str | None = None) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            cancel = self._cancels.get(job_id)
            if job is None or cancel is None or (owner is not None and job.owner != str(owner)):
                raise KeyError(f"任务不存在: {job_id}")
            if job.status in ("succeeded", "failed", "cancelled"):
                return False
            cancel.set()
            if job.status == "queued":
                job.status = "cancelled"
                job.error = "任务已取消"
                job.finished_at = now_iso()
                self._save(job)
                self._emit("job.cancelled", job)
            return True

    def wait(self, job_id: str, *, owner: str | None = None, timeout: float | None = None) -> Job:
        deadline = time.monotonic() + timeout if timeout is not None else None
        while True:
            job = self.get(job_id, owner=owner)
            if job.status in ("succeeded", "failed", "cancelled"):
                return job
            if deadline is not None and time.monotonic() >= deadline:
                return job
            time.sleep(0.02)

    def shutdown(self, wait: bool = False) -> None:
        self._executor.shutdown(wait=wait)
