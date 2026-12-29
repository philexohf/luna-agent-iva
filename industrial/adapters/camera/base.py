"""工业相机/信号适配器统一接口。

厂商 SDK（海康 MVS / Basler pylon / GenICam / 大华等）只需实现本接口，
由独立进程或服务承载，不把厂商 DLL 引入 Agent 主进程。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


class CameraError(RuntimeError):
    """相机/信号适配错误。"""


@dataclass
class CameraFrame:
    data: bytes
    format: str = "png"
    width: int = 0
    height: int = 0
    timestamp: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class CameraAdapter(ABC):
    """一个适配器实例对应一台相机/设备。"""

    type_name = "base"

    def __init__(self, camera_id: str, name: str = "", settings: dict[str, Any] | None = None):
        self.camera_id = camera_id
        self.name = name or camera_id
        self.settings = dict(settings or {})
        self.opened = False

    @abstractmethod
    def list_devices(self) -> list[dict[str, Any]]:
        """列出可用物理设备/通道。"""

    @abstractmethod
    def open(self, device_id: str | None = None) -> dict[str, Any]:
        """打开设备（幂等）；返回状态。"""

    @abstractmethod
    def close(self) -> None:
        """关闭设备（幂等）。"""

    @abstractmethod
    def grab(self, timeout: float = 5.0) -> CameraFrame:
        """抓取一帧；失败/超时抛 CameraError。"""

    def observed_connection(self) -> bool | None:
        """Return a recent observation without opening or probing hardware."""
        return None

    @abstractmethod
    def get_status(self) -> dict[str, Any]:
        """返回设备状态（是否打开、参数、连接健康等）。"""

    @abstractmethod
    def set_params(self, params: dict[str, Any]) -> dict[str, Any]:
        """设置曝光/增益等采集参数，返回生效参数。"""

    @abstractmethod
    def get_io(self) -> dict[str, Any]:
        """读取数字 IO/握手信号。"""

    @abstractmethod
    def set_io(self, signal: str, value: Any) -> dict[str, Any]:
        """写 IO/握手信号（生产写操作，必须经上层确认与快照）。"""

    @abstractmethod
    def capture_state(self) -> dict[str, Any]:
        """捕获设备参数/IO 状态，用于快照与回滚。"""

    @abstractmethod
    def restore_state(self, state: dict[str, Any]) -> None:
        """恢复设备参数/IO 状态。"""

    def start_stream(self) -> None:
        """可选：开始连续流采集（默认不支持）。"""
        raise CameraError(f"{self.type_name} 不支持连续流采集")

    def stop_stream(self) -> None:
        """可选：停止连续流采集。"""
        return None

    def __enter__(self) -> "CameraAdapter":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
