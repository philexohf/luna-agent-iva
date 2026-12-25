"""PLC / 现场信号适配层。"""

from .base import PLCAdapter, PLCError
from .modbus import ModbusTcpPLCAdapter
from .registry import PLCAdapterRegistry, default_plc_registry
from .simulator import SimulatedPLCAdapter

__all__ = [
    "PLCAdapter",
    "PLCError",
    "ModbusTcpPLCAdapter",
    "SimulatedPLCAdapter",
    "PLCAdapterRegistry",
    "default_plc_registry",
]
