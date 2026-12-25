"""模拟 PLC 适配器：支持自动/手动触发与结果信号。"""

from __future__ import annotations

import threading
import time
from typing import Any

from .base import PLCAdapter, PLCError


class SimulatedPLCAdapter(PLCAdapter):
    type_name = "simulator"

    def __init__(self, plc_id: str, name: str = "", settings: dict[str, Any] | None = None):
        super().__init__(plc_id, name, settings)
        self.auto_trigger = bool(self.settings.get("auto_trigger", True))
        self._signals: dict[str, Any] = {
            "trigger": False,
            "camera_busy": False,
            "result_ready": False,
            "reject": False,
            "plc_ok": True,
            "last_verdict": "",
        }
        self._cycle_count = 0
        self._lock = threading.Lock()
        self.connected = True

    def connect(self) -> dict[str, Any]:
        self.connected = True
        return self.get_status()

    def disconnect(self) -> None:
        self.connected = False

    def get_status(self) -> dict[str, Any]:
        return {
            "plc_id": self.plc_id,
            "name": self.name,
            "type": self.type_name,
            "connected": self.connected,
            "auto_trigger": self.auto_trigger,
            "cycle_count": self._cycle_count,
            "signals": dict(self._signals),
        }

    def get_signals(self) -> dict[str, Any]:
        return dict(self._signals)

    def read_signal(self, name: str) -> Any:
        key = str(name or "")
        if key not in self._signals:
            raise PLCError(f"参数错误: 不支持的信号 {key}，支持: {sorted(self._signals)}")
        return self._signals[key]

    def set_signal(self, name: str, value: Any) -> dict[str, Any]:
        key = str(name or "")
        if key not in self._signals:
            raise PLCError(f"参数错误: 不支持的信号 {key}，支持: {sorted(self._signals)}")
        if not isinstance(value, (bool, int, float, str)):
            raise PLCError("参数错误: 信号值应为 bool/int/float/string")
        with self._lock:
            self._signals[key] = value
        return dict(self._signals)

    def wait_trigger(self, timeout: float = 5.0, cancel_event: threading.Event | None = None) -> bool:
        deadline = time.monotonic() + max(0.01, float(timeout))
        while True:
            if cancel_event is not None and cancel_event.is_set():
                return False
            with self._lock:
                if self.auto_trigger:
                    self._cycle_count += 1
                    self._signals["trigger"] = True
                    return True
                if bool(self._signals.get("trigger")):
                    self._cycle_count += 1
                    self._signals["trigger"] = False
                    return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.02)

    def pulse_trigger(self) -> dict[str, Any]:
        with self._lock:
            self._signals["trigger"] = True
        return dict(self._signals)

    def capture_state(self) -> dict[str, Any]:
        return {"signals": dict(self._signals)}

    def restore_state(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict):
            raise PLCError("参数错误: 快照状态应为对象")
        signals = state.get("signals")
        if isinstance(signals, dict):
            with self._lock:
                for key, value in signals.items():
                    if key in self._signals:
                        self._signals[key] = value
