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

## 触发和结果发布

Modbus 轮询首次读到高电平时接受触发。此后必须先读到低电平，才能再次接受高电平。PLC 应在下一次等待触发期间保留足够的低电平时间。采集或推理期间的短脉冲可能丢失。通信错误直接上报。

每次接受触发后，先清除 `result_ready`，再采集并校验全部帧。写入 `reject` 后才置位 `result_ready`。PLC 应在就绪信号上升沿读取结果。结果无效或写入失败时，服务记录失败并尝试清除就绪信号。PLC 侧应独立处理超时和通信中断。本协议不包含 ACK。

周期记录保存在 `projects/<pid>/cycles/<cycle_id>.json`。

## 快照恢复

模拟 PLC 保留完整状态恢复。Modbus 默认不恢复任何信号，包括旧快照中的输出。仅将现场确认可恢复的配置寄存器名称加入 `settings.restore_registers`，例如 `"registers": {"gain": 10}, "restore_registers": ["gain"]`。不要加入控制命令、实时状态或执行机构输出。线圈不参与恢复。
