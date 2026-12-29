"""家用/工业 USB 摄像头适配器（基于 OpenCV VideoCapture）。

适用于 Logitech C270 等 UVC 摄像头，作为现场联调与低成本工位的采集入口。
真实工业相机（GigE/USB3 Vision/海康 MVS/Basler pylon）应按同一接口实现厂商适配器。
"""

from __future__ import annotations

import time
from typing import Any

from .base import CameraAdapter, CameraError, CameraFrame

_BACKENDS = {
    "auto": None,
    "dshow": "CAP_DSHOW",
    "msmf": "CAP_MSMF",
    "v4l2": "CAP_V4L2",
    "any": "CAP_ANY",
}

_PARAM_PROPS = {
    "width": "CAP_PROP_FRAME_WIDTH",
    "height": "CAP_PROP_FRAME_HEIGHT",
    "fps": "CAP_PROP_FPS",
    "exposure": "CAP_PROP_EXPOSURE",
    "gain": "CAP_PROP_GAIN",
    "brightness": "CAP_PROP_BRIGHTNESS",
    "contrast": "CAP_PROP_CONTRAST",
    "saturation": "CAP_PROP_SATURATION",
}


class WebcamCameraAdapter(CameraAdapter):
    type_name = "webcam"

    def __init__(self, camera_id: str, name: str = "", settings: dict[str, Any] | None = None):
        super().__init__(camera_id, name, settings)
        self.index = int(self.settings.get("index", 0))
        self.backend_name = str(self.settings.get("backend", "dshow")).lower()
        self.device_id = str(self.settings.get("device_id", "") or f"webcam:{self.index}")
        self.width = int(self.settings.get("width", 640))
        self.height = int(self.settings.get("height", 480))
        self.fps = float(self.settings.get("fps", 30.0))
        self.exposure: float | None = (
            float(self.settings["exposure"]) if self.settings.get("exposure") is not None else None
        )
        self.gain: float | None = (
            float(self.settings["gain"]) if self.settings.get("gain") is not None else None
        )
        self.jpeg_quality = int(self.settings.get("jpeg_quality", 92))
        self._cap: Any = None
        self._opened = False
        self._last_error: str | None = None
        self._last_probe_ok: bool | None = None
        self._last_probe_at = 0.0
        self._streaming = False

    @staticmethod
    def _cv2():
        try:
            import cv2  # type: ignore
        except ImportError as exc:
            raise CameraError("未安装 opencv-python，请安装：pip install opencv-python") from exc
        return cv2

    def _resolve_backend(self, cv2: Any) -> int | None:
        name = _BACKENDS.get(self.backend_name, _BACKENDS["dshow"])
        if name is None:
            return None
        return getattr(cv2, name, None)

    def _open_capture(self) -> Any:
        cv2 = self._cv2()
        backend = self._resolve_backend(cv2)
        if backend is None:
            cap = cv2.VideoCapture(self.index)
        else:
            cap = cv2.VideoCapture(self.index, int(backend))
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            raise CameraError(
                f"无法打开摄像头 index={self.index}（backend={self.backend_name}）；"
                "请确认设备已连接且未被其它程序占用"
            )
        cap.set(getattr(cv2, "CAP_PROP_FRAME_WIDTH"), self.width)
        cap.set(getattr(cv2, "CAP_PROP_FRAME_HEIGHT"), self.height)
        if hasattr(cv2, "CAP_PROP_FPS"):
            cap.set(cv2.CAP_PROP_FPS, self.fps)
        self._apply_open_params(cap, cv2)
        return cap

    def _apply_open_params(self, cap: Any, cv2: Any) -> None:
        if self.exposure is not None and hasattr(cv2, "CAP_PROP_EXPOSURE"):
            cap.set(cv2.CAP_PROP_EXPOSURE, self.exposure)
        if self.gain is not None and hasattr(cv2, "CAP_PROP_GAIN"):
            cap.set(cv2.CAP_PROP_GAIN, self.gain)

    def list_devices(self) -> list[dict[str, Any]]:
        cv2 = self._cv2()
        backend = self._resolve_backend(cv2)
        devices: list[dict[str, Any]] = []
        max_scan = int(self.settings.get("scan_max", 3))
        for index in range(max(0, max_scan)):
            cap = None
            try:
                cap = cv2.VideoCapture(index) if backend is None else cv2.VideoCapture(index, int(backend))
                if cap is not None and cap.isOpened():
                    devices.append({
                        "device_id": f"webcam:{index}",
                        "index": index,
                        "model": "UVC Camera",
                    })
            except Exception:  # noqa: BLE001
                continue
            finally:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:  # noqa: BLE001
                        pass
        return devices

    def open(self, device_id: str | None = None) -> dict[str, Any]:
        if self._opened and self._cap is not None:
            return self.get_status()
        try:
            self._cap = self._open_capture()
            self._opened = True
            self._last_error = None
            self._last_probe_ok = True
            self._last_probe_at = time.monotonic()
            # 丢弃若干帧等待自动曝光稳定
            for _ in range(int(self.settings.get("warmup_frames", 3))):
                self._cap.read()
        except CameraError:
            raise
        except Exception as exc:  # noqa: BLE001
            self._last_error = f"{type(exc).__name__}: {exc}"
            self._opened = False
            self._cap = None
            raise CameraError(self._last_error) from exc
        return self.get_status()

    def close(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:  # noqa: BLE001
                pass
        self._cap = None
        self._opened = False
        self._streaming = False

    def grab(self, timeout: float = 5.0) -> CameraFrame:
        cv2 = self._cv2()
        if not self._opened or self._cap is None:
            raise CameraError(f"摄像头 {self.camera_id} 未打开")
        ok, frame = self._cap.read()
        if not ok or frame is None:
            self._last_error = "读取摄像头帧失败（设备占用或已断开）"
            raise CameraError(self._last_error)
        h, w = frame.shape[:2]
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), max(50, min(100, self.jpeg_quality))]
        ok, buf = cv2.imencode(".jpg", frame, encode_params)
        if not ok:
            raise CameraError("JPEG 编码失败")
        return CameraFrame(
            data=buf.tobytes(),
            format="jpg",
            width=int(w),
            height=int(h),
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
            metadata={
                "camera_id": self.camera_id,
                "source": "webcam",
                "index": self.index,
                "width": int(w),
                "height": int(h),
                "exposure": self.exposure,
                "gain": self.gain,
            },
        )

    def observed_connection(self) -> bool | None:
        if self._opened and self._cap is not None:
            return True
        if time.monotonic() - self._last_probe_at < 5.0:
            return self._last_probe_ok
        return None

    def _probe(self) -> bool:
        cached = self.observed_connection()
        if cached is not None:
            return cached
        now = time.monotonic()
        cap = None
        try:
            cv2 = self._cv2()
            backend = self._resolve_backend(cv2)
            cap = cv2.VideoCapture(self.index) if backend is None else cv2.VideoCapture(self.index, int(backend))
            ok = bool(cap is not None and cap.isOpened())
        except Exception as exc:  # noqa: BLE001
            self._last_error = f"{type(exc).__name__}: {exc}"
            ok = False
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:  # noqa: BLE001
                    pass
        if not ok and self._last_error is None:
            self._last_error = f"摄像头 index={self.index} 未找到或无法打开"
        if ok:
            self._last_error = None
        self._last_probe_ok = ok
        self._last_probe_at = now
        return ok

    def get_status(self) -> dict[str, Any]:
        connected = self._probe()
        return {
            "camera_id": self.camera_id,
            "name": self.name,
            "type": self.type_name,
            "connected": connected,
            "opened": self._opened,
            "streaming": self._streaming,
            "index": self.index,
            "backend": self.backend_name,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "exposure": self.exposure,
            "gain": self.gain,
            "io": {"camera_ready": connected, "trigger": False, "plc_ok": False},
            "last_error": self._last_error,
        }

    def set_params(self, params: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(params, dict):
            raise CameraError("参数错误: params 应为对象")
        allowed = {"width", "height", "fps", "exposure", "gain", "brightness", "contrast", "saturation"}
        unknown = set(params) - allowed
        if unknown:
            raise CameraError(f"参数错误: 不支持的摄像头参数 {sorted(unknown)}，支持: {sorted(allowed)}")
        cv2 = None
        if self._cap is not None:
            cv2 = self._cv2()
        for key, value in params.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise CameraError(f"参数错误: {key} 应为数值")
            if key == "width":
                self.width = int(value)
            elif key == "height":
                self.height = int(value)
            elif key == "fps":
                self.fps = float(value)
            elif key == "exposure":
                self.exposure = float(value)
            elif key == "gain":
                self.gain = float(value)
            if self._cap is not None and cv2 is not None and key in _PARAM_PROPS:
                prop = getattr(cv2, _PARAM_PROPS[key], None)
                if prop is not None:
                    try:
                        self._cap.set(prop, float(value))
                    except Exception:  # noqa: BLE001
                        pass
        return self.capture_state()

    def get_io(self) -> dict[str, Any]:
        connected = self._probe()
        return {"camera_ready": connected, "trigger": False, "plc_ok": False}

    def set_io(self, signal: str, value: Any) -> dict[str, Any]:
        raise CameraError("参数错误: USB 摄像头不支持 IO 信号写入，请使用 PLC 适配器")

    def capture_state(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "backend": self.backend_name,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "exposure": self.exposure,
            "gain": self.gain,
            "io": self.get_io(),
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict):
            raise CameraError("参数错误: 快照状态应为对象")
        params: dict[str, Any] = {}
        for key in ("width", "height", "fps", "exposure", "gain"):
            if state.get(key) is not None:
                params[key] = state[key]
        if params:
            self.set_params(params)

    def start_stream(self) -> None:
        if not self._opened:
            self.open()
        self._streaming = True

    def stop_stream(self) -> None:
        self._streaming = False
