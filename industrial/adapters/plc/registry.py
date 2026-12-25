"""PLC 适配器注册表。"""

from __future__ import annotations

from typing import Any, Callable

from .base import PLCAdapter
from .modbus import ModbusTcpPLCAdapter
from .simulator import SimulatedPLCAdapter

PLCFactory = Callable[[str, str, dict[str, Any]], PLCAdapter]


class PLCAdapterRegistry:
    def __init__(self):
        self._factories: dict[str, PLCFactory] = {}

    def register(self, type_name: str, factory: PLCFactory) -> None:
        key = str(type_name or "").strip()
        if not key:
            raise ValueError("PLC 适配器类型不能为空")
        self._factories[key] = factory

    def has(self, type_name: str) -> bool:
        return str(type_name) in self._factories

    def types(self) -> list[str]:
        return sorted(self._factories)

    def create(self, type_name: str, *, plc_id: str, name: str = "", settings: dict[str, Any] | None = None) -> PLCAdapter:
        key = str(type_name or "").strip()
        factory = self._factories.get(key)
        if factory is None:
            raise KeyError(f"未知 PLC 适配器类型: {type_name}（已注册: {self.types()}）")
        return factory(plc_id, name, dict(settings or {}))


def default_plc_registry() -> PLCAdapterRegistry:
    registry = PLCAdapterRegistry()
    registry.register("simulator", lambda pid, name, settings: SimulatedPLCAdapter(pid, name, settings))
    registry.register("modbus_tcp", lambda pid, name, settings: ModbusTcpPLCAdapter(pid, name, settings))
    return registry
