# 工业相机适配器

当前已提供：

- `CameraAdapter` 统一接口（`base.py`）
- `SimulatedCameraAdapter` 模拟相机（`simulator.py`）：确定性图像、参数、IO 信号、快照恢复
- `AdapterRegistry`（`registry.py`）：按配置创建适配器

## 接入真实厂商 SDK

以海康 MVS / Basler pylon / GenICam 为例：

1. 在独立进程/服务中封装厂商 SDK，避免 DLL 崩溃影响 Agent 主进程；
2. 实现 `CameraAdapter` 的方法：
   - `list_devices()` → 枚举设备
   - `open()/close()` → 连接/断开
   - `grab(timeout)` → 单帧抓取，返回 PNG/JPEG 字节或原始数组转 PNG
   - `set_params()` → 曝光/增益/触发模式（生产参数变更需确认）
   - `get_io()/set_io()` → PLC 拍照请求、结果回传、剔除/急停信号
   - `capture_state()/restore_state()` → 参数/IO 状态快照
3. 注册到 `AdapterRegistry`，在 `<data>/devices/cameras.json` 配置：

```json
{
  "cameras": [
    {"id": "cam-line1", "name": "线体1缺陷相机", "type": "hikvision", "enabled": true, "settings": {}}
  ]
}
```

4. 采集结果由 `AcquisitionService` 写入项目工作区与 `acquisitions/<id>.json`，可继续走 `vision_run` 做确定性推理与 `RunRecord` 证据链。
