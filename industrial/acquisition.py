"""采集服务：相机适配器编排、帧落盘、信号读写、设备快照与采集记录。"""

from __future__ import annotations

from functools import wraps
import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from ..engine.jobs import JobManager
from ..engine.snapshot import StateSnapshotRegistry
from ..engine.tools import tool_cancelled
from .adapters.camera import AdapterRegistry, CameraAdapter, default_registry
from .adapters.camera.base import CameraError
from .project import ProjectStore
from .samples import SampleStore
from .util import (
    atomic_write_json,
    now_iso,
    read_json,
    resolve_within,
    safe_segment,
    stable_hash,
)

DEFAULT_CAMERAS = [
    {
        "id": "sim-camera-01",
        "name": "模拟工业相机",
        "type": "simulator",
        "enabled": True,
        "settings": {"width": 640, "height": 480, "defect_every": 2},
    }
]


class AcquisitionError(RuntimeError):
    pass


class _AdapterStateProvider:
    def __init__(self, adapter: CameraAdapter):
        self.adapter = adapter

    def capture(self) -> dict[str, Any]:
        return self.adapter.capture_state()

    def restore(self, state: dict[str, Any]) -> None:
        self.adapter.restore_state(state)


class DeviceBusyError(RuntimeError):
    pass


def exclusive_device_operation(method):
    # Snapshots span all adapters. A cycle may call capture and snapshot recursively.
    @wraps(method)
    def guarded(self, *args, **kwargs):
        if not self._device_lock.acquire(blocking=False):
            raise DeviceBusyError("设备忙，请等待当前采集或 PLC 周期结束")
        try:
            return method(self, *args, **kwargs)
        finally:
            self._device_lock.release()
    return guarded


class AcquisitionService:
    def __init__(
        self,
        projects: ProjectStore,
        *,
        data_dir: str | Path,
        job_manager: JobManager | None = None,
        registry: AdapterRegistry | None = None,
    ):
        self.projects = projects
        self.data_dir = Path(data_dir).resolve()
        self.devices_dir = self.data_dir / "devices"
        self.config_path = self.devices_dir / "cameras.json"
        self.snapshots_dir = self.devices_dir / "snapshots"
        self.jobs = job_manager
        self.registry = registry or default_registry()
        self._adapters: dict[str, CameraAdapter] = {}
        self._configs: list[dict[str, Any]] = []
        self.snapshots = StateSnapshotRegistry()
        self._lock = threading.Lock()
        self._device_lock = threading.RLock()
        self.reload()

    # ---------- 配置与适配器 ----------

    @exclusive_device_operation
    def reload(self) -> None:
        with self._lock:
            data = read_json(self.config_path)
            if isinstance(data, dict) and isinstance(data.get("cameras"), list):
                self._configs = [dict(c) for c in data["cameras"] if isinstance(c, dict) and c.get("id")]
            elif self.config_path.exists():
                self._configs = []
            else:
                self._configs = [dict(c) for c in DEFAULT_CAMERAS]
            self._adapters.clear()
            self.snapshots = StateSnapshotRegistry()
            for cfg in self._configs:
                self._adapters[cfg["id"]] = self._create_adapter(cfg)

    def _create_adapter(self, cfg: dict[str, Any]) -> CameraAdapter:
        cid = safe_segment(str(cfg["id"]), "camera_id")
        type_name = str(cfg.get("type") or "simulator")
        name = str(cfg.get("name") or cid)
        settings = cfg.get("settings") if isinstance(cfg.get("settings"), dict) else {}
        try:
            adapter = self.registry.create(type_name, camera_id=cid, name=name, settings=settings)
        except KeyError as exc:
            raise AcquisitionError(str(exc)) from exc
        self.snapshots.register(cid, _AdapterStateProvider(adapter))
        return adapter

    def _save_configs(self) -> None:
        atomic_write_json(self.config_path, {"cameras": self._configs})

    @exclusive_device_operation
    def upsert_camera(self, cfg: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(cfg, dict) or not cfg.get("id"):
            raise ValueError("参数错误: camera id 不能为空")
        cid = safe_segment(str(cfg["id"]), "camera_id")
        entry = {
            "id": cid,
            "name": str(cfg.get("name") or cid),
            "type": str(cfg.get("type") or "simulator"),
            "enabled": bool(cfg.get("enabled", True)),
            "settings": dict(cfg.get("settings") or {}) if isinstance(cfg.get("settings"), dict) else {},
        }
        if not self.registry.has(entry["type"]):
            raise ValueError(f"参数错误: 未知适配器类型 {entry['type']}（已注册: {self.registry.types()}）")
        self._configs = [c for c in self._configs if c.get("id") != cid] + [entry]
        if not self.config_path.exists():
            self._save_configs()
        else:
            self._save_configs()
        self.reload()
        return entry

    @exclusive_device_operation
    def remove_camera(self, camera_id: str) -> None:
        cid = safe_segment(camera_id, "camera_id")
        self._configs = [c for c in self._configs if c.get("id") != cid]
        self._save_configs()
        self.reload()

    def _adapter(self, camera_id: str) -> CameraAdapter:
        cid = safe_segment(camera_id, "camera_id")
        adapter = self._adapters.get(cid)
        if adapter is None:
            raise ValueError(f"参数错误: 相机不存在: {camera_id}")
        return adapter

    def _cfg(self, camera_id: str) -> dict[str, Any]:
        for cfg in self._configs:
            if cfg.get("id") == camera_id:
                return cfg
        raise ValueError(f"参数错误: 相机不存在: {camera_id}")

    def approval_state(self, camera_id=None, snapshot_id=None):
        """Passive fingerprint only. Never open devices to ask for approval."""
        with self._lock:
            configs = [c for c in self._configs if not camera_id or c.get("id") == camera_id]
            states = [c for c in self.list_cameras(passive=True) if not camera_id or c["id"] == camera_id]
            snapshot = None
            if snapshot_id:
                snapshot = read_json(self.snapshots_dir / f"{safe_segment(snapshot_id, 'snapshot_id')}.json")
            return stable_hash([configs, states, snapshot])

    def list_cameras(self, *, passive: bool = False) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for cfg in self._configs:
            cid = str(cfg.get("id"))
            adapter = self._adapters.get(cid)
            available = False
            error = None
            status: dict[str, Any] = {}
            if adapter is not None:
                try:
                    if passive:
                        status = {"connected": adapter.observed_connection()}
                        available = bool(cfg.get("enabled", True)) and status["connected"]
                    else:
                        status = adapter.get_status()
                        available = bool(cfg.get("enabled", True)) and status.get("connected", True) is not False
                except Exception as exc:  # noqa: BLE001
                    error = f"{type(exc).__name__}: {exc}"
            items.append({
                "id": cid,
                "name": cfg.get("name", cid),
                "type": cfg.get("type", "simulator"),
                "enabled": bool(cfg.get("enabled", True)),
                "available": available,
                "error": error,
                "status": status,
            })
        return items

    def status(self, camera_id: str) -> dict[str, Any]:
        self._cfg(camera_id)
        adapter = self._adapter(camera_id)
        status = adapter.get_status()
        status["available"] = bool(self._cfg(camera_id).get("enabled", True)) and status.get("connected", True) is not False
        return status

    # ---------- 采集 ----------

    def _acq_path(self, project_id: str, acq_id: str) -> Path:
        return self.data_dir / "projects" / safe_segment(project_id, "project_id") / "acquisitions" / f"{safe_segment(acq_id, 'acq_id')}.json"

    def _save_acq(self, record: dict[str, Any]) -> None:
        atomic_write_json(self._acq_path(record["project_id"], record["acquisition_id"]), record)

    @exclusive_device_operation
    def capture(
        self,
        *,
        project_id: str,
        camera_id: str,
        user_id: str = "default",
        count: int = 1,
        params: dict[str, Any] | None = None,
        save_subdir: str | None = None,
        timeout: float = 5.0,
        cancel_event: threading.Event | None = None,
        progress: Callable[[float, str], None] | None = None,
    ) -> dict[str, Any]:
        self.projects.get(project_id, owner=user_id)
        cfg = self._cfg(camera_id)
        if not cfg.get("enabled", True):
            raise ValueError(f"参数错误: 相机已停用: {camera_id}")
        if isinstance(count, bool) or not isinstance(count, int) or count < 1 or count > 50:
            raise ValueError("参数错误: count 应为 1..50 的整数")
        if params is not None and not isinstance(params, dict):
            raise ValueError("参数错误: params 应为对象")
        adapter = self._adapter(camera_id)
        workspace = self.projects.workspace(project_id, owner=user_id)
        acq_id = f"acq_{uuid.uuid4().hex[:12]}"
        sub = str(save_subdir).strip().strip("/\\") if save_subdir else ""
        rel_dir = f"{sub}/{acq_id}" if sub else f"captures/{acq_id}"
        try:
            out_dir = resolve_within(workspace, rel_dir)
        except ValueError as exc:
            raise ValueError(f"安全拒绝: 采集目录越出工作区: {save_subdir}") from exc
        out_dir.mkdir(parents=True, exist_ok=True)
        record: dict[str, Any] = {
            "acquisition_id": acq_id,
            "project_id": project_id,
            "owner": user_id,
            "camera_id": camera_id,
            "camera_type": cfg.get("type", "simulator"),
            "count": count,
            "params": dict(params or {}),
            "save_dir": rel_dir,
            "status": "running",
            "frames": [],
            "error": None,
            "started_at": now_iso(),
            "finished_at": None,
        }
        try:
            adapter.open(str(cfg.get("device_id") or "") or None)
            applied = adapter.set_params(params) if params else adapter.capture_state()
            record["applied_params"] = applied
            if progress:
                progress(0.0, f"采集 {count} 帧")
            samples = SampleStore(self.projects, project_id, user_id)
            for index in range(count):
                if (cancel_event is not None and cancel_event.is_set()) or tool_cancelled():
                    raise AcquisitionError("用户取消")
                frame = adapter.grab(timeout=timeout)
                ext = (frame.format or "png").lower().replace("jpeg", "jpg")
                filename = f"frame_{index:04d}.{ext}"
                target = out_dir / filename
                target.write_bytes(frame.data)
                rel_file = target.relative_to(workspace).as_posix()
                rec = samples.archive(rel_file, frame.data, camera_id=camera_id, acquisition_id=acq_id)
                record["frames"].append({
                    "file": rel_file,
                    "sha256": rec.sha256,
                    "sample_id": rec.id,
                    "width": frame.width,
                    "height": frame.height,
                    "timestamp": frame.timestamp or now_iso(),
                    "metadata": frame.metadata,
                })
                if progress:
                    progress((index + 1) / count, f"已采集 {index + 1}/{count}")
            record["status"] = "succeeded"
            record["finished_at"] = now_iso()
            self._save_acq(record)
            self.projects.trace(project_id, "camera.capture", acq_id, {"camera_id": camera_id, "count": count}, owner=user_id)
        except Exception as exc:  # noqa: BLE001
            record["status"] = "failed"
            record["error"] = f"{type(exc).__name__}: {exc}"
            record["finished_at"] = now_iso()
            self._save_acq(record)
            self.projects.trace(project_id, "camera.capture_failed", acq_id, {"error": record["error"]}, owner=user_id)
            if isinstance(exc, (ValueError, AcquisitionError, CameraError)):
                raise
            raise AcquisitionError(record["error"]) from exc
        return record

    def get_acquisition(self, acq_id: str, *, user_id: str = "default") -> dict[str, Any]:
        needle = safe_segment(acq_id, "acq_id")
        for project in self.projects.list(owner=user_id):
            path = self._acq_path(project.id, needle)
            data = read_json(path)
            if isinstance(data, dict) and data.get("owner") == str(user_id):
                return data
        raise KeyError(f"采集记录不存在: {acq_id}")

    def list_acquisitions(self, project_id: str, *, user_id: str = "default", limit: int = 20) -> list[dict[str, Any]]:
        self.projects.get(project_id, owner=user_id)
        folder = self.data_dir / "projects" / safe_segment(project_id, "project_id") / "acquisitions"
        if not folder.is_dir():
            return []
        files = sorted(folder.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        items: list[dict[str, Any]] = []
        for path in files[: max(1, int(limit))]:
            data = read_json(path)
            if isinstance(data, dict) and data.get("owner") == str(user_id):
                items.append(data)
        return items

    # ---------- 信号与设备快照 ----------

    def read_signals(self, camera_id: str) -> dict[str, Any]:
        self._cfg(camera_id)
        adapter = self._adapter(camera_id)
        return adapter.get_io()

    @exclusive_device_operation
    def write_signal(
        self,
        *,
        project_id: str,
        camera_id: str,
        signal: str,
        value: Any,
        user_id: str = "default",
    ) -> dict[str, Any]:
        self.projects.get(project_id, owner=user_id)
        self._cfg(camera_id)
        adapter = self._adapter(camera_id)
        before = self.snapshot(project_id=project_id, user_id=user_id)
        io = adapter.set_io(str(signal), value)
        self.projects.trace(
            project_id,
            "camera.signal_write",
            f"{camera_id}.{signal}={value}",
            {"camera_id": camera_id, "signal": signal, "value": value, "snapshot_id": before["snapshot_id"]},
            owner=user_id,
        )
        return {"ok": True, "camera_id": camera_id, "signal": signal, "value": value, "io": io, "snapshot_id": before["snapshot_id"]}

    @exclusive_device_operation
    def snapshot(self, *, project_id: str | None = None, user_id: str = "default") -> dict[str, Any]:
        if project_id is not None:
            self.projects.get(project_id, owner=user_id)
        snap = self.snapshots.snapshot()
        snapshot_id = f"snap_{uuid.uuid4().hex[:12]}"
        payload = {"snapshot_id": snapshot_id, **snap}
        atomic_write_json(self.snapshots_dir / f"{snapshot_id}.json", payload)
        if project_id is not None:
            self.projects.trace(project_id, "device.snapshot", snapshot_id, {"providers": self.snapshots.names()}, owner=user_id)
        return payload

    @exclusive_device_operation
    def restore(self, snapshot_id: str, *, project_id: str | None = None, user_id: str = "default") -> dict[str, Any]:
        if project_id is not None:
            self.projects.get(project_id, owner=user_id)
        path = self.snapshots_dir / f"{safe_segment(snapshot_id, 'snapshot_id')}.json"
        data = read_json(path)
        if not isinstance(data, dict) or not isinstance(data.get("states"), dict):
            raise ValueError(f"参数错误: 快照不存在: {snapshot_id}")
        restored = self.snapshots.restore_all(data["states"])
        if project_id is not None:
            self.projects.trace(project_id, "device.restore", snapshot_id, {"restored": restored}, owner=user_id)
        return {"ok": True, "snapshot_id": snapshot_id, "restored": restored}

    def list_snapshots(self, limit: int = 20) -> list[dict[str, Any]]:
        if not self.snapshots_dir.is_dir():
            return []
        files = sorted(self.snapshots_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        items: list[dict[str, Any]] = []
        for path in files[: max(1, int(limit))]:
            data = read_json(path)
            if isinstance(data, dict):
                items.append({
                    "snapshot_id": data.get("snapshot_id", path.stem),
                    "captured_at": data.get("captured_at", ""),
                    "providers": sorted((data.get("states") or {}).keys()),
                })
        return items
