"""相机适配器注册表与配置加载。

厂商接入方式：
1. 实现 CameraAdapter 子类（建议放在独立进程/服务里，通过适配器类或 RPC 调用）；
2. 在 `AdapterRegistry.register("hikvision", factory)` 注册；
3. 在 `<data>/devices/cameras.json` 写入 `{"cameras": [{"id": ..., "type": "hikvision", ...}]}`。
"""

from __future__ import annotations

from typing import Any, Callable

from .base import CameraAdapter
from .simulator import SimulatedCameraAdapter
from .webcam import WebcamCameraAdapter

AdapterFactory = Callable[[str, str, dict[str, Any]], CameraAdapter]


class AdapterRegistry:
    def __init__(self):
        self._factories: dict[str, AdapterFactory] = {}

    def register(self, type_name: str, factory: AdapterFactory) -> None:
        key = str(type_name or "").strip()
        if not key:
            raise ValueError("适配器类型不能为空")
        self._factories[key] = factory

    def has(self, type_name: str) -> bool:
        return str(type_name) in self._factories

    def types(self) -> list[str]:
        return sorted(self._factories)

    def create(self, type_name: str, *, camera_id: str, name: str = "", settings: dict[str, Any] | None = None) -> CameraAdapter:
        key = str(type_name or "").strip()
        factory = self._factories.get(key)
        if factory is None:
            raise KeyError(f"未知相机适配器类型: {type_name}（已注册: {self.types()}）")
        return factory(camera_id, name, dict(settings or {}))


def default_registry() -> AdapterRegistry:
    registry = AdapterRegistry()
    registry.register("simulator", lambda cid, name, settings: SimulatedCameraAdapter(cid, name, settings))
    registry.register("webcam", lambda cid, name, settings: WebcamCameraAdapter(cid, name, settings))
    return registry
