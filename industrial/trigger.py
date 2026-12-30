"""PLC 触发闭环服务：触发 → 采集 → 推理 → 结果/剔除信号回写 → 周期记录。"""

from __future__ import annotations

import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from ..engine.tools import tool_cancelled
from .acquisition import AcquisitionService, exclusive_device_operation
from .adapters.plc import PLCAdapter, PLCAdapterRegistry, default_plc_registry
from .adapters.plc.base import PLCError
from .project import ProjectStore
from .util import atomic_write_json, now_iso, read_json, safe_segment, stable_hash
from .vision.runner import VisionRunner

DEFAULT_PLCS = [
    {
        "id": "sim-plc-01",
        "name": "模拟 PLC",
        "type": "simulator",
        "enabled": True,
        "settings": {"auto_trigger": True},
    }
]


class TriggerError(RuntimeError):
    pass


class _PLCStateProvider:
    def __init__(self, adapter: PLCAdapter):
        self.adapter = adapter

    def capture(self) -> dict[str, Any]:
        return self.adapter.capture_state()

    def restore(self, state: dict[str, Any]) -> None:
        self.adapter.restore_state(state)


class TriggerService:
    def __init__(
        self,
        projects: ProjectStore,
        acquisition: AcquisitionService,
        vision_runner: VisionRunner,
        *,
        data_dir: str | Path,
        registry: PLCAdapterRegistry | None = None,
    ):
        self.projects = projects
        self.acquisition = acquisition
        self._device_lock = acquisition._device_lock
        self.vision = vision_runner
        self.data_dir = Path(data_dir).resolve()
        self.config_path = self.data_dir / "devices" / "plcs.json"
        self.registry = registry or default_plc_registry()
        self._configs: list[dict[str, Any]] = []
        self._adapters: dict[str, PLCAdapter] = {}
        self._lock = threading.Lock()
        self.reload()

    @exclusive_device_operation
    def reload(self) -> None:
        with self._lock:
            data = read_json(self.config_path)
            if isinstance(data, dict) and isinstance(data.get("plcs"), list):
                self._configs = [dict(c) for c in data["plcs"] if isinstance(c, dict) and c.get("id")]
            elif self.config_path.exists():
                self._configs = []
            else:
                self._configs = [dict(c) for c in DEFAULT_PLCS]
            self._adapters.clear()
            for cfg in self._configs:
                plc_id = safe_segment(str(cfg["id"]), "plc_id")
                type_name = str(cfg.get("type") or "simulator")
                try:
                    adapter = self.registry.create(
                        type_name,
                        plc_id=plc_id,
                        name=str(cfg.get("name") or plc_id),
                        settings=cfg.get("settings") if isinstance(cfg.get("settings"), dict) else {},
                    )
                except KeyError as exc:
                    raise TriggerError(str(exc)) from exc
                self._adapters[plc_id] = adapter
                if self.acquisition is not None:
                    try:
                        self.acquisition.snapshots.register(plc_id, _PLCStateProvider(adapter))
                    except Exception:  # noqa: BLE001
                        pass

    def _cfg(self, plc_id: str) -> dict[str, Any]:
        for cfg in self._configs:
            if cfg.get("id") == plc_id:
                return cfg
        raise ValueError(f"参数错误: PLC 不存在: {plc_id}")

    def _adapter(self, plc_id: str) -> PLCAdapter:
        pid = safe_segment(plc_id, "plc_id")
        adapter = self._adapters.get(pid)
        if adapter is None:
            raise ValueError(f"参数错误: PLC 不存在: {plc_id}")
        return adapter

    def _ensure_connected(self, adapter: PLCAdapter) -> None:
        if not adapter.connected:
            adapter.connect()

    def approval_state(self, plc_id=None):
        with self._lock:
            configs = [c for c in self._configs if not plc_id or c.get("id") == plc_id]
            states = [c for c in self.list_plcs(passive=True) if not plc_id or c["id"] == plc_id]
            return stable_hash([configs, states])

    def list_plcs(self, *, passive: bool = False) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for cfg in self._configs:
            pid = str(cfg.get("id"))
            adapter = self._adapters.get(pid)
            status: dict[str, Any] = {}
            error = None
            if adapter is not None:
                try:
                    status = {"connected": adapter.connected} if passive else adapter.get_status()
                except Exception as exc:  # noqa: BLE001
                    error = f"{type(exc).__name__}: {exc}"
            enabled = bool(cfg.get("enabled", True))
            items.append({
                "id": pid,
                "name": cfg.get("name", pid),
                "type": cfg.get("type", "simulator"),
                "enabled": enabled,
                "available": enabled and error is None and bool(status.get("connected", False)),
                "error": error,
                "status": status,
            })
        return items

    def status(self, plc_id: str, *, connect: bool = True) -> dict[str, Any]:
        cfg = self._cfg(plc_id)
        adapter = self._adapter(plc_id)
        error = None
        if connect and cfg.get("enabled", True) and not adapter.connected:
            try:
                self._ensure_connected(adapter)
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
        status = adapter.get_status()
        if error:
            status["error"] = error
        status["available"] = bool(cfg.get("enabled", True)) and error is None and bool(status.get("connected"))
        return status

    @exclusive_device_operation
    def upsert_plc(self, cfg: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(cfg, dict) or not cfg.get("id"):
            raise ValueError("参数错误: PLC id 不能为空")
        plc_id = safe_segment(str(cfg["id"]), "plc_id")
        type_name = str(cfg.get("type") or "simulator")
        if not self.registry.has(type_name):
            raise ValueError(f"参数错误: 未知 PLC 适配器类型 {type_name}（已注册: {self.registry.types()}）")
        entry = {
            "id": plc_id,
            "name": str(cfg.get("name") or plc_id),
            "type": type_name,
            "enabled": bool(cfg.get("enabled", True)),
            "settings": dict(cfg.get("settings") or {}) if isinstance(cfg.get("settings"), dict) else {},
        }
        self._configs = [c for c in self._configs if c.get("id") != plc_id] + [entry]
        atomic_write_json(self.config_path, {"plcs": self._configs})
        self.reload()
        return entry

    # ---------- 周期记录 ----------

    def _cycles_dir(self, project_id: str) -> Path:
        path = self.data_dir / "projects" / safe_segment(project_id, "project_id") / "cycles"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _save_cycle(self, record: dict[str, Any]) -> None:
        path = self._cycles_dir(record["project_id"]) / f"{safe_segment(record['cycle_id'], 'cycle_id')}.json"
        atomic_write_json(path, record)

    def list_cycles(self, project_id: str, *, user_id: str = "default", limit: int = 50) -> list[dict[str, Any]]:
        self.projects.get(project_id, owner=user_id)
        folder = self._cycles_dir(project_id)
        files = sorted(folder.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        items: list[dict[str, Any]] = []
        for path in files[: max(1, int(limit))]:
            data = read_json(path)
            if isinstance(data, dict) and data.get("owner") == str(user_id):
                items.append(data)
        return items

    def get_cycle(self, cycle_id: str, *, user_id: str = "default") -> dict[str, Any]:
        needle = safe_segment(cycle_id, "cycle_id")
        for project in self.projects.list(owner=user_id):
            data = read_json(self._cycles_dir(project.id) / f"{needle}.json")
            if isinstance(data, dict) and data.get("owner") == str(user_id):
                return data
        raise KeyError(f"触发周期记录不存在: {cycle_id}")

    # ---------- 写信号 / 触发闭环 ----------

    @exclusive_device_operation
    def write_signal(
        self,
        *,
        project_id: str,
        plc_id: str,
        signal: str,
        value: Any,
        user_id: str = "default",
    ) -> dict[str, Any]:
        self.projects.get(project_id, owner=user_id)
        cfg = self._cfg(plc_id)
        if not cfg.get("enabled", True):
            raise ValueError(f"参数错误: PLC 已停用: {plc_id}")
        adapter = self._adapter(plc_id)
        self._ensure_connected(adapter)
        before = self.acquisition.snapshot(project_id=project_id, user_id=user_id)
        signals = adapter.set_signal(str(signal), value)
        self.projects.trace(
            project_id,
            "plc.signal_write",
            f"{plc_id}.{signal}={value}",
            {"plc_id": plc_id, "signal": signal, "value": value, "snapshot_id": before["snapshot_id"]},
            owner=user_id,
        )
        return {
            "ok": True,
            "plc_id": plc_id,
            "signal": signal,
            "value": value,
            "signals": signals,
            "snapshot_id": before["snapshot_id"],
        }

    def _optional_set(self, adapter: PLCAdapter, name: str, value: Any) -> None:
        try:
            adapter.set_signal(name, value)
        except Exception:  # noqa: BLE001 - 可选信号未配置时忽略
            pass

    @exclusive_device_operation
    def run_cycle(
        self,
        *,
        project_id: str,
        camera_id: str,
        plc_id: str,
        model_id: str,
        user_id: str = "default",
        solution_id: str | None = None,
        cycles: int = 1,
        frames_per_trigger: int = 1,
        timeout: float = 5.0,
        auto_reject: bool = True,
        params: dict[str, Any] | None = None,
        vision_params: dict[str, Any] | None = None,
        seed: int | None = None,
        cancel_event: threading.Event | None = None,
        progress: Callable[[float, str], None] | None = None,
    ) -> dict[str, Any]:
        self.projects.get(project_id, owner=user_id)
        cfg = self._cfg(plc_id)
        if not cfg.get("enabled", True):
            raise ValueError(f"参数错误: PLC 已停用: {plc_id}")
        if isinstance(cycles, bool) or not isinstance(cycles, int) or cycles < 1 or cycles > 20:
            raise ValueError("参数错误: cycles 应为 1..20 的整数")
        if isinstance(frames_per_trigger, bool) or not isinstance(frames_per_trigger, int) or frames_per_trigger < 1 or frames_per_trigger > 20:
            raise ValueError("参数错误: frames_per_trigger 应为 1..20 的整数")
        adapter = self._adapter(plc_id)
        self.acquisition.status(camera_id)  # 校验相机存在
        self._ensure_connected(adapter)
        snapshot = self.acquisition.snapshot(project_id=project_id, user_id=user_id)
        results: list[dict[str, Any]] = []
        try:
            for index in range(cycles):
                if (cancel_event is not None and cancel_event.is_set()) or tool_cancelled():
                    raise TriggerError("用户取消")
                cycle_id = f"cyc_{uuid.uuid4().hex[:12]}"
                record: dict[str, Any] = {
                    "cycle_id": cycle_id,
                    "project_id": project_id,
                    "owner": user_id,
                    "cycle_index": index + 1,
                    "plc_id": plc_id,
                    "camera_id": camera_id,
                    "model_id": model_id,
                    "solution_id": solution_id,
                    "snapshot_id": snapshot["snapshot_id"],
                    "status": "waiting_trigger",
                    "acquisition_id": None,
                    "run_id": None,
                    "verdict": None,
                    "frames": [],
                    "signals_after": {},
                    "error": None,
                    "started_at": now_iso(),
                    "finished_at": None,
                }
                try:
                    if progress:
                        progress(index / cycles, f"周期 {index + 1}/{cycles}：等待 PLC 触发")
                    if not adapter.wait_trigger(timeout=timeout, cancel_event=cancel_event):
                        raise TriggerError(f"等待 PLC 触发超时（{timeout}s）")
                    adapter.set_signal("result_ready", False)
                    self._optional_set(adapter, "camera_busy", True)
                    acq = self.acquisition.capture(
                        project_id=project_id,
                        camera_id=camera_id,
                        user_id=user_id,
                        count=frames_per_trigger,
                        params=params,
                        cancel_event=cancel_event,
                        save_subdir="captures/cycles",
                    )
                    record["acquisition_id"] = acq["acquisition_id"]
                    record["frames"] = [f["file"] for f in acq["frames"]]
                    run_id = self.vision.run(
                        model_id=model_id,
                        images=record["frames"],
                        params=vision_params,
                        project_id=project_id,
                        user_id=user_id,
                        solution_id=solution_id,
                        seed=seed,
                        cancel_event=cancel_event,
                    )
                    record["run_id"] = run_id
                    run = self.vision.get_run(run_id, user_id=user_id)
                    if (run.status != "succeeded" or len(run.results) != frames_per_trigger
                            or len(record["frames"]) != frames_per_trigger
                            or sorted(item["file"] for item in run.results) != sorted(record["frames"])):
                        raise TriggerError("Incomplete or mismatched inspection results")
                    frame_verdicts = [item.get("verdict") for item in run.results]
                    if any(v not in ("OK", "NG") for v in frame_verdicts):
                        raise TriggerError("Invalid frame verdict")
                    if (cancel_event is not None and cancel_event.is_set()) or tool_cancelled():
                        raise TriggerError("Inspection cancelled")
                    verdict = "NG" if any(v == "NG" for v in frame_verdicts) else "OK"
                    ng_count = sum(1 for v in frame_verdicts if v == "NG")
                    record["verdict"] = verdict
                    record["frame_verdicts"] = frame_verdicts
                    record["ng_count"] = ng_count
                    try:
                        adapter.set_signal("reject", bool(auto_reject and verdict == "NG"))
                        self._optional_set(adapter, "last_verdict", verdict)
                        adapter.set_signal("result_ready", True)
                    except Exception as exc:  # noqa: BLE001
                        raise TriggerError(f"回写 PLC 结果信号失败: {exc}") from exc
                    self._optional_set(adapter, "camera_busy", False)
                    try:
                        record["signals_after"] = dict(adapter.get_signals())
                    except Exception:  # noqa: BLE001
                        record["signals_after"] = {}
                    record["status"] = "succeeded"
                    record["finished_at"] = now_iso()
                    self._save_cycle(record)
                    self.projects.trace(
                        project_id,
                        "plc.cycle",
                        f"{plc_id} {verdict}",
                        {"cycle_id": cycle_id, "run_id": run_id, "verdict": verdict, "reject": bool(auto_reject and verdict == "NG")},
                        owner=user_id,
                    )
                    results.append({
                        "cycle_id": cycle_id,
                        "status": "succeeded",
                        "verdict": verdict,
                        "ng_count": ng_count,
                        "run_id": run_id,
                        "acquisition_id": record["acquisition_id"],
                        "reject": bool(auto_reject and verdict == "NG"),
                        "signals": record["signals_after"],
                    })
                except Exception as exc:  # noqa: BLE001
                    self._optional_set(adapter, "result_ready", False)
                    self._optional_set(adapter, "camera_busy", False)
                    record["status"] = "cancelled" if (cancel_event is not None and cancel_event.is_set()) else "failed"
                    record["error"] = f"{type(exc).__name__}: {exc}"
                    record["finished_at"] = now_iso()
                    try:
                        record["signals_after"] = dict(adapter.get_signals())
                    except Exception:  # noqa: BLE001
                        record["signals_after"] = {}
                    self._save_cycle(record)
                    self.projects.trace(
                        project_id,
                        "plc.cycle_failed",
                        cycle_id,
                        {"error": record["error"]},
                        owner=user_id,
                    )
                    raise TriggerError(record["error"]) from exc
                if progress:
                    progress((index + 1) / cycles, f"周期 {index + 1}/{cycles} 完成：{record['verdict']}")
        finally:
            self._optional_set(adapter, "camera_busy", False)
        succeeded = [r for r in results if r["status"] == "succeeded"]
        return {
            "ok": True,
            "plc_id": plc_id,
            "camera_id": camera_id,
            "snapshot_id": snapshot["snapshot_id"],
            "cycles": results,
            "total": len(succeeded),
            "ng": sum(1 for r in succeeded if r["verdict"] == "NG"),
        }
