"""PLC 适配器、Modbus TCP 与触发闭环（触发→采集→推理→回写信号）。"""

from __future__ import annotations

import json
import pytest
import socket
import struct
import threading

from fastapi.testclient import TestClient

from luna_industrial.industrial.acquisition import AcquisitionService
from luna_industrial.industrial.adapters.plc import SimulatedPLCAdapter
from luna_industrial.industrial.adapters.plc.base import PLCError
from luna_industrial.industrial.adapters.plc.modbus import (
    ModbusTcpPLCAdapter,
    build_mbap,
    parse_mbap_response,
)
from luna_industrial.industrial.agent import IndustrialAgent
from luna_industrial.industrial.policy import RISK_PRODUCTION, risk_for
from luna_industrial.industrial.project import ProjectStore
from luna_industrial.industrial.runs import RunStore
from luna_industrial.industrial.server import build_app
from luna_industrial.industrial.trigger import TriggerError, TriggerService
from luna_industrial.industrial.vision.models import VisionModelRegistry
from luna_industrial.industrial.vision.runner import VisionRunner

from _fakes import FakeLLM


def test_simulated_plc_adapter_signals_trigger_and_state():
    plc = SimulatedPLCAdapter("plc-01", "模拟PLC", {"auto_trigger": True})
    assert plc.connected is True
    assert plc.wait_trigger(timeout=0.1) is True
    assert plc.get_status()["cycle_count"] == 1
    assert plc.read_signal("reject") is False
    plc.set_signal("reject", True)
    assert plc.read_signal("reject") is True
    state = plc.capture_state()
    plc.set_signal("reject", False)
    plc.restore_state(state)
    assert plc.read_signal("reject") is True
    try:
        plc.set_signal("nope", 1)
        assert False
    except PLCError:
        pass
    manual = SimulatedPLCAdapter("plc-02", settings={"auto_trigger": False})
    assert manual.wait_trigger(timeout=0.03) is False
    manual.pulse_trigger()
    assert manual.wait_trigger(timeout=0.2) is True
    assert manual.read_signal("trigger") is False


def test_modbus_frames_and_adapter_against_local_server():
    frame = build_mbap(7, 1, b"\x01\x00\x00\x00\x01")
    assert frame[:4] == struct.pack(">HH", 7, 0)
    fc, pdu = parse_mbap_response(build_mbap(7, 1, b"\x01\x01\x01"))
    assert fc == 1 and pdu[2] == 1
    try:
        parse_mbap_response(build_mbap(1, 1, b"\x81\x02"))
        assert False
    except PLCError as exc:
        assert "异常响应" in str(exc)

    coils = {0: False}
    regs = {0: 0}
    stop = threading.Event()

    def serve():
        srv = socket.socket()
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        srv.settimeout(0.5)
        port_holder.append(srv.getsockname()[1])
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            with conn:
                conn.settimeout(0.5)
                while not stop.is_set():
                    try:
                        header = conn.recv(7)
                    except socket.timeout:
                        continue
                    if not header:
                        break
                    if len(header) < 7:
                        break
                    tid, pid, length, uid = struct.unpack(">HHHB", header)
                    pdu = conn.recv(max(0, length - 1))
                    fc = pdu[0]
                    if fc == 0x01:
                        addr, qty = struct.unpack(">HH", pdu[1:5])
                        byte = 1 if coils.get(addr) else 0
                        resp = struct.pack(">BBB", 0x01, 1, byte)
                    elif fc == 0x05:
                        addr, val = struct.unpack(">HH", pdu[1:5])
                        coils[addr] = val == 0xFF00
                        resp = pdu
                    elif fc == 0x03:
                        addr, qty = struct.unpack(">HH", pdu[1:5])
                        resp = struct.pack(">BBH", 0x03, 2, regs.get(addr, 0))
                    elif fc == 0x06:
                        addr, val = struct.unpack(">HH", pdu[1:5])
                        regs[addr] = val
                        resp = pdu
                    else:
                        resp = struct.pack(">BB", fc | 0x80, 1)
                    conn.sendall(struct.pack(">HHHB", tid, 0, len(resp) + 1, uid) + resp)
        srv.close()

    port_holder: list[int] = []
    th = threading.Thread(target=serve, daemon=True)
    th.start()
    for _ in range(50):
        if port_holder:
            break
        import time as _time
        _time.sleep(0.01)
    port = port_holder[0]
    plc = ModbusTcpPLCAdapter("mb1", "Modbus", {
        "host": "127.0.0.1", "port": port, "timeout": 1.0,
        "coils": {"trigger": 0, "reject": 0},
        "registers": {"cycle_count": 0},
    })
    status = plc.connect()
    assert status["connected"] is True
    assert plc.read_signal("trigger") is False
    plc.set_signal("reject", True)
    assert plc.read_signal("reject") is True
    plc.set_signal("cycle_count", 12)
    assert plc.read_signal("cycle_count") == 12
    state = plc.capture_state()
    plc.set_signal("reject", False)
    assert state == {"signals": {}}
    plc.restore_state({"signals": {"reject": True, "cycle_count": 99}})
    assert plc.read_signal("reject") is False
    assert plc.read_signal("cycle_count") == 12
    plc.disconnect()
    stop.set()
    th.join(timeout=2)


def _setup(tmp_path):
    base = tmp_path / "data"
    projects = ProjectStore(base)
    p = projects.create("P")
    acquisition = AcquisitionService(projects, data_dir=base)
    vision = VisionRunner(projects, RunStore(projects), VisionModelRegistry(base))
    trigger = TriggerService(projects, acquisition, vision, data_dir=base)
    return projects, acquisition, vision, trigger, p


def test_trigger_closed_loop_signals_and_restore(tmp_path):
    projects, acquisition, vision, trigger, p = _setup(tmp_path)
    plcs = trigger.list_plcs()
    assert plcs[0]["id"] == "sim-plc-01" and plcs[0]["available"] is True
    result = trigger.run_cycle(
        project_id=p.id,
        camera_id="sim-camera-01",
        plc_id="sim-plc-01",
        model_id="builtin-anomaly-v1",
        cycles=2,
    )
    assert result["ok"] is True and result["total"] == 2 and result["ng"] == 1
    assert [c["verdict"] for c in result["cycles"]] == ["OK", "NG"]
    assert result["cycles"][0]["reject"] is False
    assert result["cycles"][1]["reject"] is True
    assert result["cycles"][0]["signals"]["result_ready"] is True
    assert result["cycles"][1]["signals"]["last_verdict"] == "NG"
    runs = RunStore(projects).list(p.id)
    assert len(runs) == 2
    cycles = trigger.list_cycles(p.id)
    assert len(cycles) == 2
    assert trigger.get_cycle(result["cycles"][0]["cycle_id"])["run_id"] == result["cycles"][0]["run_id"]
    # 快照恢复会同时回滚相机与 PLC 信号
    restored = acquisition.restore(result["snapshot_id"], project_id=p.id)
    assert "sim-plc-01" in restored["restored"] and "sim-camera-01" in restored["restored"]
    st = trigger.status("sim-plc-01")
    assert st["signals"]["reject"] is False and st["signals"]["result_ready"] is False
    assert st["signals"]["last_verdict"] == ""


def test_trigger_timeout_records_failed_cycle(tmp_path):
    base = tmp_path / "data"
    (base / "devices").mkdir(parents=True, exist_ok=True)
    (base / "devices" / "plcs.json").write_text(json.dumps({"plcs": [
        {"id": "manual-plc", "name": "手动", "type": "simulator", "enabled": True,
         "settings": {"auto_trigger": False}}
    ]}), encoding="utf-8")
    projects = ProjectStore(base)
    p = projects.create("P")
    acquisition = AcquisitionService(projects, data_dir=base)
    vision = VisionRunner(projects, RunStore(projects), VisionModelRegistry(base))
    trigger = TriggerService(projects, acquisition, vision, data_dir=base)
    try:
        trigger.run_cycle(
            project_id=p.id, camera_id="sim-camera-01", plc_id="manual-plc",
            model_id="builtin-anomaly-v1", timeout=0.05,
        )
        assert False
    except TriggerError as exc:
        assert "超时" in str(exc)
    cycles = trigger.list_cycles(p.id)
    assert len(cycles) == 1 and cycles[0]["status"] == "failed"


def test_plc_tools_and_server_routes(tmp_path):
    assert risk_for("plc_cycle_run")["level"] == RISK_PRODUCTION
    agent = IndustrialAgent(
        llm=FakeLLM([
            {"tool_calls": [{"name": "plc_cycle_run", "args": {
                "plc_id": "sim-plc-01", "camera_id": "sim-camera-01",
                "model_id": "builtin-anomaly-v1", "cycles": 1,
            }}]},
            "触发闭环完成",
        ]),
        data_dir=tmp_path / "data",
        confirm=lambda *_: True,
        max_turns=4,
    )
    p = agent.projects.create("P")
    agent.set_current_project(p.id)
    assert "触发闭环完成" in agent.chat("运行一次触发周期")
    payload = json.loads([m["content"] for m in agent.messages if m.get("role") == "tool"][0])
    assert payload["ok"] is True and payload["cycles"][0]["verdict"] == "OK"
    tools = {t.name: t for t in agent.tools}
    assert json.loads(tools["plc_list"].handler({}))["plcs"][0]["id"] == "sim-plc-01"
    assert json.loads(tools["plc_status"].handler({"plc_id": "sim-plc-01"}))["connected"] is True
    cycles = json.loads(tools["plc_cycles"].handler({}))
    assert len(cycles["cycles"]) == 1

    app = build_app(data_dir=tmp_path / "server_data", llm=FakeLLM([]))
    client = TestClient(app)
    pid = client.post("/api/projects", json={"name": "P"}).json()["project"]["id"]
    client.post("/api/projects/switch", json={"project_id": pid})
    assert client.get("/api/plcs").json()["plcs"][0]["id"] == "sim-plc-01"
    assert client.get("/api/plcs/sim-plc-01/status").json()["status"]["connected"] is True
    body = {"project_id": pid, "camera_id": "sim-camera-01", "model_id": "builtin-anomaly-v1", "cycles": 1}
    assert client.post("/api/plcs/sim-plc-01/cycle", json=body).status_code == 400
    r = client.post("/api/plcs/sim-plc-01/cycle", json={**body, "confirm": True})
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["ok"] is True and data["cycles"][0]["verdict"] == "OK"
    assert client.get(f"/api/projects/{pid}/cycles").json()["cycles"]
    assert client.get(f"/api/cycles/{data['cycles'][0]['cycle_id']}").json()["cycle"]["verdict"] == "OK"


def test_modbus_trigger_requires_rearm(monkeypatch):
    plc = ModbusTcpPLCAdapter("test")
    levels = iter([True, True, False, True])
    monkeypatch.setattr(plc, "read_signal", lambda key: next(levels))
    assert plc.wait_trigger()
    assert plc.wait_trigger()
    assert list(levels) == []

    def disconnected(key):
        raise PLCError("offline")

    monkeypatch.setattr(plc, "read_signal", disconnected)
    with pytest.raises(PLCError, match="offline"):
        plc.wait_trigger()


def test_modbus_restore_allowlist(monkeypatch):
    plc = ModbusTcpPLCAdapter("test", settings={
        "registers": {"gain": 1, "reject": 2}, "restore_registers": ["gain"],
    })
    writes = {}
    monkeypatch.setattr(plc, "read_signal", lambda key: 13)
    monkeypatch.setattr(plc, "set_signal", writes.__setitem__)
    state = plc.capture_state()
    assert state == {"signals": {"gain": 13}}
    state["signals"]["reject"] = 1
    plc.restore_state(state)
    assert writes == {"gain": 13}


@pytest.mark.parametrize("fault", [None, "empty", "missing", "unknown", "cancelled", "wrong_file", "reject"])
def test_publish_only_complete_results(tmp_path, monkeypatch, fault):
    _, _, vision, trigger, p = _setup(tmp_path)
    plc = trigger._adapter("sim-plc-01")
    writes = []
    get_run = vision.get_run
    set_signal = plc.set_signal

    def inspect(run_id, **kwargs):
        run = get_run(run_id, **kwargs)
        if fault == "empty":
            run.results.clear()
        elif fault == "missing":
            run.results[0].pop("verdict")
        elif fault == "unknown":
            run.results[0]["verdict"] = "UNKNOWN"
        elif fault == "cancelled":
            run.status = "cancelled"
        elif fault == "wrong_file":
            run.results[0]["file"] = "other.jpg"
        return run

    def write(key, value):
        writes.append((key, value))
        if fault == "reject" and key == "reject":
            raise PLCError("offline")
        return set_signal(key, value)

    monkeypatch.setattr(vision, "get_run", inspect)
    monkeypatch.setattr(plc, "set_signal", write)
    kwargs = dict(project_id=p.id, camera_id="sim-camera-01", plc_id="sim-plc-01",
                  model_id="builtin-anomaly-v1")
    if fault:
        with pytest.raises(TriggerError):
            trigger.run_cycle(**kwargs)
        assert ("result_ready", True) not in writes
        assert trigger.list_cycles(p.id)[0]["status"] == "failed"
    else:
        trigger.run_cycle(**kwargs)
        assert writes.index(("result_ready", False)) < writes.index(("reject", False))
        assert writes.index(("reject", False)) < writes.index(("result_ready", True))

def test_cycle_excludes_parallel_capture_and_write(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from luna_industrial.industrial.acquisition import DeviceBusyError

    _, acquisition, _, trigger, p = _setup(tmp_path)
    plc = trigger._adapter("sim-plc-01")
    waiting = threading.Event()
    release = threading.Event()

    def wait(**kwargs):
        waiting.set()
        return release.wait(5)

    monkeypatch.setattr(plc, "wait_trigger", wait)
    args = dict(project_id=p.id, camera_id="sim-camera-01", plc_id="sim-plc-01",
                model_id="builtin-anomaly-v1")
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(trigger.run_cycle, **args)
        try:
            assert waiting.wait(3)
            with pytest.raises(DeviceBusyError):
                trigger.run_cycle(**args)
            with pytest.raises(DeviceBusyError):
                acquisition.capture(project_id=p.id, camera_id=args["camera_id"])
            with pytest.raises(DeviceBusyError):
                trigger.write_signal(project_id=p.id, plc_id=args["plc_id"], signal="reject", value=True)
            with pytest.raises(DeviceBusyError):
                acquisition.reload()
        finally:
            release.set()
        assert first.result()["ok"]
    assert trigger.run_cycle(**args)["ok"]
