"""PLC/现场信号适配器统一接口。

用于拍照请求触发、结果回传、剔除/报警等数字信号；厂商协议（Modbus TCP / OPC UA / S7 等）
只需实现本接口并注册到 PLCAdapterRegistry。
"""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from typing import Any


class PLCError(RuntimeError):
    pass


class PLCAdapter(ABC):
    type_name = "base"

    def __init__(self, plc_id: str, name: str = "", settings: dict[str, Any] | None = None):
        self.plc_id = plc_id
        self.name = name or plc_id
        self._trigger_high = False
        self.settings = dict(settings or {})
        self.connected = False

    @abstractmethod
    def connect(self) -> dict[str, Any]:
        """建立连接（幂等）；返回状态。"""

    @abstractmethod
    def disconnect(self) -> None:
        """断开连接（幂等）。"""

    @abstractmethod
    def get_status(self) -> dict[str, Any]:
        """返回连接与信号快照。"""

    @abstractmethod
    def get_signals(self) -> dict[str, Any]:
        """读取全部映射信号。"""

    @abstractmethod
    def read_signal(self, name: str) -> Any:
        """读取单个信号。"""

    @abstractmethod
    def set_signal(self, name: str, value: Any) -> dict[str, Any]:
        """写单个信号（生产写操作，必须经上层确认/快照）。"""

    @abstractmethod
    def capture_state(self) -> dict[str, Any]:
        """捕获信号状态用于快照/恢复。"""

    @abstractmethod
    def restore_state(self, state: dict[str, Any]) -> None:
        """恢复信号状态。"""

    def wait_trigger(self, timeout: float = 5.0, cancel_event: threading.Event | None = None) -> bool:
        """等待触发信号（默认轮询 trigger 信号）。"""
        deadline = time.monotonic() + max(0.01, float(timeout))
        while True:
            if cancel_event is not None and cancel_event.is_set():
                return False
            high = bool(self.read_signal("trigger"))
            rising = high and not self._trigger_high
            self._trigger_high = high
            if rising:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(min(0.05, max(0.005, timeout / 20)))
