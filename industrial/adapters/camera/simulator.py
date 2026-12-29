"""模拟工业相机适配器：无硬件可测，输出确定性图像与可读写 IO。"""

from __future__ import annotations

import io
import time
from typing import Any

from .base import CameraAdapter, CameraError, CameraFrame


class SimulatedCameraAdapter(CameraAdapter):
    type_name = "simulator"

    def __init__(self, camera_id: str, name: str = "", settings: dict[str, Any] | None = None):
        super().__init__(camera_id, name, settings)
        settings = self.settings
        self.width = int(settings.get("width", 640))
        self.height = int(settings.get("height", 480))
        self.defect_every = max(1, int(settings.get("defect_every", 2)))
        self.exposure_us = float(settings.get("exposure_us", 8000.0))
        self.gain_db = float(settings.get("gain_db", 0.0))
        self._counter = 0
        self._io: dict[str, Any] = {
            "camera_ready": True,
            "trigger": False,
            "plc_ok": True,
            "reject": False,
        }
        self._connected = True
        self._last_error: str | None = None
        self._stream = False

    def list_devices(self) -> list[dict[str, Any]]:
        if not self._connected:
            return []
        return [{"device_id": f"{self.camera_id}:sim0", "serial": "SIM-0001", "model": "SimCam-1"}]

    def open(self, device_id: str | None = None) -> dict[str, Any]:
        if not self._connected:
            raise CameraError(f"模拟相机 {self.camera_id} 未连接")
        if not self.opened:
            self._counter = 0
        self.opened = True
        return self.get_status()

    def close(self) -> None:
        self.opened = False
        self._stream = False

    def grab(self, timeout: float = 5.0) -> CameraFrame:
        if not self.opened:
            raise CameraError(f"相机 {self.camera_id} 未打开")
        if not self._connected:
            raise CameraError(f"相机 {self.camera_id} 连接断开")
        from PIL import Image, ImageDraw

        index = self._counter
        self._counter += 1
        img = Image.new("RGB", (self.width, self.height), (128, 128, 128))
        draw = ImageDraw.Draw(img)
        if index % self.defect_every == self.defect_every - 1:
            x0 = max(1, self.width // 6)
            y0 = max(1, self.height // 6)
            x1 = min(self.width - 2, x0 + max(8, self.width // 4))
            y1 = min(self.height - 2, y0 + max(8, self.height // 4))
            draw.rectangle([x0, y0, x1, y1], fill=(5, 5, 5))
            verdict_hint = "NG"
        else:
            verdict_hint = "OK"
        draw.text((4, 4), f"{self.camera_id} #{index} {verdict_hint}", fill=(40, 40, 40))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        data = buf.getvalue()
        return CameraFrame(
            data=data,
            format="png",
            width=self.width,
            height=self.height,
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
            metadata={
                "camera_id": self.camera_id,
                "frame_index": index,
                "exposure_us": self.exposure_us,
                "gain_db": self.gain_db,
                "trigger": bool(self._io.get("trigger", False)),
            },
        )

    def observed_connection(self) -> bool:
        return self._connected

    def get_status(self) -> dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "name": self.name,
            "type": self.type_name,
            "connected": self._connected,
            "opened": self.opened,
            "streaming": self._stream,
            "width": self.width,
            "height": self.height,
            "exposure_us": self.exposure_us,
            "gain_db": self.gain_db,
            "io": dict(self._io),
            "last_error": self._last_error,
        }

    def set_params(self, params: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(params, dict):
            raise CameraError("参数错误: params 应为对象")
        allowed = {"exposure_us", "gain_db", "width", "height", "defect_every"}
        unknown = set(params) - allowed
        if unknown:
            raise CameraError(f"参数错误: 不支持的相机参数 {sorted(unknown)}，支持: {sorted(allowed)}")
        for key in ("exposure_us", "gain_db"):
            if key in params:
                value = params[key]
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise CameraError(f"参数错误: {key} 应为数值")
                setattr(self, key, float(value))
        for key in ("width", "height"):
            if key in params:
                value = params[key]
                if isinstance(value, bool) or not isinstance(value, int) or value < 16 or value > 8192:
                    raise CameraError(f"参数错误: {key} 应为 16..8192 的整数")
                setattr(self, key, int(value))
        if "defect_every" in params:
            value = params["defect_every"]
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise CameraError("参数错误: defect_every 应为 >=1 的整数")
            self.defect_every = int(value)
        return {
            "exposure_us": self.exposure_us,
            "gain_db": self.gain_db,
            "width": self.width,
            "height": self.height,
            "defect_every": self.defect_every,
        }

    def get_io(self) -> dict[str, Any]:
        return dict(self._io)

    def set_io(self, signal: str, value: Any) -> dict[str, Any]:
        key = str(signal or "").strip()
        if key not in self._io:
            raise CameraError(f"参数错误: 不支持的信号 {key}，支持: {sorted(self._io)}")
        if not isinstance(value, (bool, int, float, str)):
            raise CameraError("参数错误: 信号值应为 bool/int/float/string")
        self._io[key] = value
        return dict(self._io)

    def capture_state(self) -> dict[str, Any]:
        return {
            "exposure_us": self.exposure_us,
            "gain_db": self.gain_db,
            "width": self.width,
            "height": self.height,
            "defect_every": self.defect_every,
            "io": dict(self._io),
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict):
            raise CameraError("参数错误: 快照状态应为对象")
        for key in ("exposure_us", "gain_db", "width", "height", "defect_every"):
            if key in state:
                setattr(self, key, state[key])
        if isinstance(state.get("io"), dict):
            self._io.update(state["io"])

    def start_stream(self) -> None:
        if not self.opened:
            self.open()
        self._stream = True

    def stop_stream(self) -> None:
        self._stream = False
