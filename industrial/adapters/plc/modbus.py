"""最小 Modbus TCP PLC 适配器（纯标准库，无第三方依赖）。

仅实现线圈读写（FC01/FC05）与保持寄存器读写（FC03/FC06），覆盖常见拍照触发、
结果回传、剔除/报警信号场景。复杂工艺参数请用 OPC UA/S7 适配器或扩展本类。
"""

from __future__ import annotations

import socket
import struct
import threading
from typing import Any

from .base import PLCAdapter, PLCError


def build_mbap(transaction_id: int, unit_id: int, pdu: bytes) -> bytes:
    return struct.pack(">HHHB", transaction_id & 0xFFFF, 0, len(pdu) + 1, unit_id & 0xFF) + pdu


def parse_mbap_response(data: bytes) -> tuple[int, bytes]:
    if len(data) < 7:
        raise PLCError("Modbus 响应过短")
    _tid, _pid, length, _uid = struct.unpack(">HHHB", data[:7])
    pdu = data[7 : 7 + max(0, length - 1)]
    if not pdu:
        raise PLCError("Modbus 响应缺少 PDU")
    function = pdu[0]
    if function & 0x80:
        code = pdu[1] if len(pdu) > 1 else -1
        raise PLCError(f"Modbus 异常响应: function=0x{function & 0x7F:02x} code={code}")
    return function, pdu


class ModbusTcpPLCAdapter(PLCAdapter):
    type_name = "modbus_tcp"

    def __init__(self, plc_id: str, name: str = "", settings: dict[str, Any] | None = None):
        super().__init__(plc_id, name, settings)
        self.host = str(self.settings.get("host", "127.0.0.1"))
        self.port = int(self.settings.get("port", 502))
        self.unit_id = int(self.settings.get("unit_id", 1))
        self.timeout = float(self.settings.get("timeout", 2.0))
        self.coils: dict[str, int] = {
            str(k): int(v) for k, v in (self.settings.get("coils") or {}).items()
        }
        self.registers: dict[str, int] = {
            str(k): int(v) for k, v in (self.settings.get("registers") or {}).items()
        }
        self._sock: socket.socket | None = None
        self._lock = threading.Lock()
        self._tid = 0

    def _require_connected(self) -> socket.socket:
        if self._sock is None:
            raise PLCError(f"Modbus PLC {self.plc_id} 未连接")
        return self._sock

    def connect(self) -> dict[str, Any]:
        if self._sock is None:
            try:
                sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
                sock.settimeout(self.timeout)
            except OSError as exc:
                raise PLCError(f"Modbus 连接失败 {self.host}:{self.port}: {exc}") from exc
            self._sock = sock
        self.connected = True
        return self.get_status()

    def disconnect(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
        self._sock = None
        self.connected = False

    def _request(self, pdu: bytes) -> bytes:
        sock = self._require_connected()
        with self._lock:
            self._tid = (self._tid + 1) & 0xFFFF
            frame = build_mbap(self._tid, self.unit_id, pdu)
            try:
                sock.sendall(frame)
                header = self._recv_exact(sock, 7)
                _tid, _pid, length, _uid = struct.unpack(">HHHB", header)
                body = self._recv_exact(sock, max(0, length - 1))
            except OSError as exc:
                raise PLCError(f"Modbus 通信失败: {exc}") from exc
            return parse_mbap_response(header + body)[1]

    @staticmethod
    def _recv_exact(sock: socket.socket, size: int) -> bytes:
        chunks = bytearray()
        while len(chunks) < size:
            part = sock.recv(size - len(chunks))
            if not part:
                raise PLCError("Modbus 连接被关闭")
            chunks.extend(part)
        return bytes(chunks)

    def _read_coil(self, address: int) -> bool:
        pdu = struct.pack(">BHH", 0x01, address, 1)
        resp = self._request(pdu)
        if len(resp) < 3 or resp[0] != 0x01:
            raise PLCError("Modbus FC01 响应非法")
        return bool(resp[2] & 0x01)

    def _write_coil(self, address: int, value: bool) -> None:
        pdu = struct.pack(">BHH", 0x05, address, 0xFF00 if value else 0x0000)
        resp = self._request(pdu)
        if len(resp) < 5 or resp[0] != 0x05:
            raise PLCError("Modbus FC05 响应非法")

    def _read_register(self, address: int) -> int:
        pdu = struct.pack(">BHH", 0x03, address, 1)
        resp = self._request(pdu)
        if len(resp) < 4 or resp[0] != 0x03:
            raise PLCError("Modbus FC03 响应非法")
        return struct.unpack(">H", resp[2:4])[0]

    def _write_register(self, address: int, value: int) -> None:
        pdu = struct.pack(">BHH", 0x06, address, int(value) & 0xFFFF)
        resp = self._request(pdu)
        if len(resp) < 5 or resp[0] != 0x06:
            raise PLCError("Modbus FC06 响应非法")

    def _kinds(self) -> dict[str, str]:
        return {**{k: "coil" for k in self.coils}, **{k: "register" for k in self.registers}}

    def get_signals(self) -> dict[str, Any]:
        return {name: self.read_signal(name) for name in self._kinds()}

    def read_signal(self, name: str) -> Any:
        key = str(name or "")
        if key in self.coils:
            return self._read_coil(self.coils[key])
        if key in self.registers:
            return self._read_register(self.registers[key])
        raise PLCError(f"参数错误: 不支持的信号 {key}，支持: {sorted(self._kinds())}")

    def set_signal(self, name: str, value: Any) -> dict[str, Any]:
        key = str(name or "")
        if key in self.coils:
            self._write_coil(self.coils[key], bool(value))
        elif key in self.registers:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise PLCError(f"参数错误: 寄存器信号 {key} 应为数值")
            self._write_register(self.registers[key], int(value))
        else:
            raise PLCError(f"参数错误: 不支持的信号 {key}，支持: {sorted(self._kinds())}")
        return self.get_signals()

    def get_status(self) -> dict[str, Any]:
        signals: dict[str, Any] = {}
        error = None
        if self._sock is not None:
            try:
                signals = self.get_signals()
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
        return {
            "plc_id": self.plc_id,
            "name": self.name,
            "type": self.type_name,
            "connected": self.connected and self._sock is not None and error is None,
            "host": self.host,
            "port": self.port,
            "unit_id": self.unit_id,
            "coils": dict(self.coils),
            "registers": dict(self.registers),
            "signals": signals,
            "error": error,
        }

    def _restorable_registers(self) -> list[str]:
        # Only explicitly designated configuration registers can be replayed.
        names = self.settings.get("restore_registers", [])
        excluded = {"trigger", "reject", "result_ready", "camera_busy", "last_verdict",
                    "alarm", "ack", "cycle_count"}
        if not isinstance(names, list) or any(
            not isinstance(name, str) or name not in self.registers or name in self.coils
            or name.lower() in excluded or list(self.registers.values()).count(self.registers[name]) != 1
            for name in names
        ):
            raise PLCError("Invalid restore_registers configuration")
        return names

    def capture_state(self) -> dict[str, Any]:
        return {"signals": {key: self.read_signal(key) for key in self._restorable_registers()}}

    def restore_state(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict) or not isinstance(state.get("signals", {}), dict):
            raise PLCError("Invalid PLC snapshot")
        signals = state.get("signals", {})
        for name in self._restorable_registers():
            if name in signals:
                self.set_signal(name, signals[name])
