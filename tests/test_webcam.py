"""WebcamCameraAdapter：可选硬件测试（无摄像头时跳过）。"""

from __future__ import annotations

import pytest

from luna_industrial.industrial.adapters.camera import WebcamCameraAdapter, default_registry


def test_webcam_adapter_registered():
    registry = default_registry()
    assert registry.has("webcam")
    assert "webcam" in registry.types()


def test_webcam_adapter_capture_if_hardware_available():
    pytest.importorskip("cv2")
    cam = WebcamCameraAdapter("webcam-test", "测试摄像头", {"index": 0, "width": 640, "height": 480})
    status = cam.get_status()
    if not status.get("connected"):
        pytest.skip("当前环境未连接可用摄像头")
    opened = cam.open()
    assert opened["opened"] is True
    frame = cam.grab()
    assert frame.format == "jpg" and frame.width > 0 and frame.height > 0 and len(frame.data) > 100
    state = cam.capture_state()
    cam.set_params({"width": 320, "height": 240})
    cam.restore_state(state)
    assert cam.width == 640 and cam.height == 480
    with pytest.raises(Exception):
        cam.set_io("trigger", True)
    cam.close()
