# PLC / 现场信号适配器

- `PLCAdapter` 统一接口：连接、信号读写、触发等待、状态快照/恢复
- `SimulatedPLCAdapter`：模拟 PLC（自动/手动触发、`camera_busy/result_ready/reject/last_verdict` 等信号）
- `ModbusTcpPLCAdapter`：纯标准库 Modbus TCP（线圈 FC01/FC05、保持寄存器 FC03/FC06）

配置位于 `<data>/devices/plcs.json`：

```json
{
  "plcs": [
    {"id": "sim-plc-01", "name": "模拟PLC", "type": "simulator", "enabled": true, "settings": {"auto_trigger": true}},
    {
      "id": "plc-line1",
      "name": "线体1 PLC",
      "type": "modbus_tcp",
      "enabled": true,
      "settings": {
        "host": "192.168.1.10",
        "port": 502,
        "unit_id": 1,
        "coils": {"trigger": 0, "camera_busy": 1, "result_ready": 2, "reject": 3, "plc_ok": 4},
        "registers": {"cycle_count": 0}
      }
    }
  ]
}
```

触发周期流程：等待 PLC `trigger` → 相机采集 → 确定性推理 → 写 `result_ready` / `reject` / `last_verdict` → 保存周期记录（`projects/<pid>/cycles/<cycle_id>.json`）。PLC 状态自动注册到设备快照体系，可由 `device_snapshot/device_restore` 统一回滚。
