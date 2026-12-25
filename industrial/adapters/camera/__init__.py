"""工业相机适配器接口、模拟器与注册表。"""

from .base import CameraAdapter, CameraError, CameraFrame
from .registry import AdapterRegistry, default_registry
from .simulator import SimulatedCameraAdapter
from .webcam import WebcamCameraAdapter

__all__ = [
    "CameraAdapter",
    "CameraError",
    "CameraFrame",
    "AdapterRegistry",
    "SimulatedCameraAdapter",
    "WebcamCameraAdapter",
    "default_registry",
]
