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
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

JOB_STATUS = ("queued", "running", "succeeded", "failed", "cancelled")


# Only submissions made inside a tool dispatch inherit this application check.
_preflight = ContextVar("job_preflight", default=None)


@contextmanager
def job_preflight(check, decision_id):
    token = _preflight.set((check, decision_id))
    try:
        yield
    finally:
        _preflight.reset(token)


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
    cancel_requested: bool = False
    finalizing: bool = False
    decision_id: str | None = None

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
            cancel_requested=bool(data.get("cancel_requested")),
            finalizing=bool(data.get("finalizing")),
            decision_id=data.get("decision_id"),
        )


class JobContext:
    def __init__(self, manager: "JobManager", job_id: str, cancel_event: threading.Event):
        self._manager = manager
        self.job_id = job_id
        self.cancel_event = cancel_event

    def begin_commit(self, message: str) -> None:
        """Atomically stop accepting cancellation before publishing irreversible results."""
        self._manager._begin_commit(self.job_id, message)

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
        self._save_lock = threading.Lock()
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

    def _save(self, job: Job, *, required: bool = False) -> None:
        try:
            path = self._jobs_dir()
            if path is None:
                return
            # Serialize snapshot and replace so a slow progress write cannot overwrite a terminal state.
            with self._save_lock:
                atomic_write_json(path / f"{job.id}.json", job.to_dict())
        except Exception:
            if required:
                raise RuntimeError("任务检查点写入失败") from None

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
            if file.name != f"{job.id}.json":
                continue
            if job.status in ("queued", "running"):
                job.finalizing = False
                job.message = "进程重启，任务中断"
                job.status = "failed"
                job.error = "进程重启，任务中断"
                job.finished_at = now_iso()
                self._save(job)
            self._jobs[job.id] = job
        self._trim_locked()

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
        reuse_active: bool = False,
    ) -> Job:
        preflight, decision_id = _preflight.get() or (None, None)
        job = Job(id=f"job_{uuid.uuid4().hex[:12]}", owner=str(owner), kind=str(kind),
                  metadata=dict(metadata or {}), decision_id=decision_id)
        cancel = threading.Event()
        with self._lock:
            if reuse_active:
                for current in self._jobs.values():
                    if (current.status in ("queued", "running") and current.owner == job.owner
                            and current.kind == job.kind and current.metadata == job.metadata):
                        return Job.from_dict(current.to_dict())
            # Do not publish or reuse a job whose intent could not be saved.
            self._save(job, required=True)
            self._jobs[job.id] = job
            self._cancels[job.id] = cancel
            self._trim_locked()
        self._emit("job.created", job)
        try:
            self._executor.submit(self._run, job.id, fn, preflight)
        except RuntimeError:
            self.cancel(job.id, owner=job.owner)
            raise
        return job

    def _trim_locked(self) -> None:
        if len(self._jobs) <= self._max_history:
            return
        finished = [j for j in self._jobs.values() if j.status in ("succeeded", "failed", "cancelled")]
        finished.sort(key=lambda j: j.finished_at or j.created_at)
        for job in finished[: len(self._jobs) - self._max_history]:
            self._jobs.pop(job.id, None)
            self._cancels.pop(job.id, None)

    def _run(self, job_id: str, fn: Callable[[JobContext], Any], preflight=None) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            cancel = self._cancels.get(job_id)
            if job is None or cancel is None:
                return
            if cancel.is_set():
                # cancel() already finalized and notified this queued job.
                return
            job.status = "running"
            job.started_at = now_iso()
            job.message = "running"
        ctx = JobContext(self, job_id, cancel)
        try:
            self._save(job, required=True)
            self._emit("job.started", job)
            if preflight is not None:
                preflight(job.owner, job.metadata.get("project_id"))
            if cancel.is_set():
                raise RuntimeError("任务已取消")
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
                job.message = job.status
                job.finalizing = False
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
                job.message = "cancelled"
            else:
                job.status = "succeeded"
                job.progress = 1.0
                job.result = result
                job.message = "done"
            job.finalizing = False
            job.finished_at = now_iso()
            # wait()/get() must not observe success before its receipt is saved.
            try:
                self._save(job, required=True)
            except RuntimeError:
                job.status = "failed"
                job.error = job.message = "任务回执写入失败，请人工核实结果，勿重复执行"
                self._save(job)
        self._emit(f"job.{job.status}", job)

    def _begin_commit(self, job_id: str, message: str) -> None:
        with self._lock:
            job = self._jobs[job_id]
            if job.status != "running" or job.cancel_requested:
                raise RuntimeError("任务已取消，未提交结果")
            job.finalizing = True
            job.message = message
            job.progress = .99
        self._save(job, required=True)

    def _update(self, job_id: str, *, progress: float | None = None, message: str | None = None) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status not in ("queued", "running") or job.cancel_requested or job.finalizing:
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

    def list(self, *, owner: str | None = None, kind: str | None = None, limit: int | None = 50,
             metadata: dict[str, Any] | None = None, active_only: bool = False) -> list[Job]:
        with self._lock:
            items = [
                Job.from_dict(job.to_dict())
                for job in self._jobs.values()
                if (owner is None or job.owner == str(owner)) and (kind is None or job.kind == kind)
                and (not active_only or job.status in ("queued", "running"))
                and all(job.metadata.get(k) == v for k, v in (metadata or {}).items())
            ]
        items.sort(key=lambda j: j.created_at + j.id, reverse=True)
        return items if limit is None else items[: max(1, int(limit))]

    def cancel(self, job_id: str, *, owner: str | None = None) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            cancel = self._cancels.get(job_id)
            if job is None or (owner is not None and job.owner != str(owner)):
                raise KeyError(f"任务不存在: {job_id}")
            if cancel is None or job.status not in ("queued", "running") or job.finalizing or job.cancel_requested:
                return False
            cancel.set()
            job.cancel_requested = True
            queued = job.status == "queued"
            if queued:
                job.status = "cancelled"
                job.error = "任务已取消"
                job.message = "cancelled"
                job.finished_at = now_iso()
            else:
                job.message = "已请求取消，等待当前步骤停止"
        self._save(job)
        if queued:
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
