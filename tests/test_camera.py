"""工业相机适配器、采集服务、信号/快照与 tools/API 集成。"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from luna_industrial.industrial.acquisition import AcquisitionService
from luna_industrial.industrial.adapters.camera import SimulatedCameraAdapter
from luna_industrial.industrial.agent import IndustrialAgent
from luna_industrial.industrial.project import ProjectStore
from luna_industrial.industrial.runs import RunStore
from luna_industrial.industrial.server import build_app
from luna_industrial.industrial.vision.models import VisionModelRegistry
from luna_industrial.industrial.vision.runner import VisionRunner

from _fakes import FakeLLM


def test_simulated_camera_adapter_contract():
    cam = SimulatedCameraAdapter("cam-01", "模拟相机", {"width": 160, "height": 120, "defect_every": 2})
    assert cam.list_devices()[0]["device_id"] == "cam-01:sim0"
    status = cam.open()
    assert status["opened"] is True
    f0 = cam.grab()
    f1 = cam.grab()
    assert f0.width == 160 and f0.height == 120
    assert f0.metadata["frame_index"] == 0 and f1.metadata["frame_index"] == 1
    # 写入/读取 IO 与状态快照
    assert cam.get_io()["reject"] is False
    cam.set_io("reject", True)
    assert cam.get_io()["reject"] is True
    state = cam.capture_state()
    cam.set_io("reject", False)
    cam.set_params({"exposure_us": 12000})
    cam.restore_state(state)
    assert cam.get_io()["reject"] is True
    assert cam.get_status()["exposure_us"] == 8000.0
    try:
        cam.set_params({"unknown": 1})
        assert False
    except Exception:
        pass
    try:
        cam.set_io("nope", 1)
        assert False
    except Exception:
        pass
    cam.close()


def _setup(tmp_path):
    base = tmp_path / "data"
    projects = ProjectStore(base)
    p = projects.create("P")
    service = AcquisitionService(projects, data_dir=base)
    return projects, service, p


def test_acquisition_service_capture_and_vision_chain(tmp_path):
    projects, service, p = _setup(tmp_path)
    cams = service.list_cameras()
    assert cams[0]["id"] == "sim-camera-01" and cams[0]["available"] is True
    status = service.status("sim-camera-01")
    assert status["connected"] is True and "trigger" in status["io"]

    acq = service.capture(project_id=p.id, camera_id="sim-camera-01", count=3)
    assert acq["status"] == "succeeded" and len(acq["frames"]) == 3
    ws = projects.workspace(p.id)
    for frame in acq["frames"]:
        assert (ws / frame["file"]).is_file()
        assert len(frame["sha256"]) == 64
        assert frame["file"].startswith(f"captures/{acq['acquisition_id']}/")
    assert service.get_acquisition(acq["acquisition_id"])["owner"] == "default"
    assert service.list_acquisitions(p.id)[0]["acquisition_id"] == acq["acquisition_id"]
    # 采集帧进入确定性推理链路：模拟器 0/1/2 → OK/NG/OK
    runs = RunStore(projects)
    runner = VisionRunner(projects, runs, VisionModelRegistry(tmp_path / "data"))
    run_id = runner.run(
        model_id="builtin-anomaly-v1",
        images=[f["file"] for f in acq["frames"]],
        project_id=p.id,
    )
    rec = runs.get(run_id)
    from luna_industrial.industrial.samples import SampleStore
    store = SampleStore(projects, p.id, "default")
    for frame, result in zip(acq["frames"], rec.results):
        assert frame["sample_id"] == result["sample_id"]
        assert store.get(frame["sample_id"]).acquisition_id == acq["acquisition_id"]
    assert [r["verdict"] for r in rec.results] == ["OK", "NG", "OK"]


def test_acquisition_path_guard_and_errors(tmp_path):
    projects, service, p = _setup(tmp_path)
    try:
        service.capture(project_id=p.id, camera_id="sim-camera-01", count=1, save_subdir="../../outside")
        assert False
    except ValueError:
        pass
    try:
        service.capture(project_id=p.id, camera_id="sim-camera-01", count=0)
        assert False
    except ValueError:
        pass
    try:
        service.capture(project_id=p.id, camera_id="missing", count=1)
        assert False
    except ValueError:
        pass


def test_signal_write_snapshot_restore(tmp_path):
    projects, service, p = _setup(tmp_path)
    service.capture(project_id=p.id, camera_id="sim-camera-01", count=1, params={"exposure_us": 9000})
    snap = service.snapshot(project_id=p.id)
    sid = snap["snapshot_id"]
    assert "sim-camera-01" in snap["states"]
    res = service.write_signal(project_id=p.id, camera_id="sim-camera-01", signal="reject", value=True)
    assert res["snapshot_id"] and res["io"]["reject"] is True
    assert service.read_signals("sim-camera-01")["reject"] is True
    restored = service.restore(sid, project_id=p.id)
    assert "sim-camera-01" in restored["restored"]
    assert service.read_signals("sim-camera-01")["reject"] is False
    assert service.status("sim-camera-01")["exposure_us"] == 9000.0
    assert service.list_snapshots()
    try:
        service.restore("snap_missing")
        assert False
    except ValueError:
        pass


def test_camera_tools_via_agent_and_background_job(tmp_path):
    agent = IndustrialAgent(
        llm=FakeLLM([
            {"tool_calls": [{"name": "camera_capture", "args": {
                "camera_id": "sim-camera-01", "count": 2, "model_id": "builtin-anomaly-v1"
            }}]},
            "采集并推理完成",
        ]),
        data_dir=tmp_path / "data",
        confirm=lambda *_: True,
        max_turns=4,
    )
    p = agent.projects.create("P")
    agent.set_current_project(p.id)
    assert "采集并推理完成" in agent.chat("采集两帧并推理")
    pay = json.loads([m["content"] for m in agent.messages if m.get("role") == "tool"][0])
    assert pay["ok"] is True and pay["count"] == 2 and pay["run_id"]
    rec = agent.runs.get(pay["run_id"])
    assert [r["verdict"] for r in rec.results] == ["OK", "NG"]
    tools = {t.name: t for t in agent.tools}
    assert json.loads(tools["camera_list"].handler({}))["cameras"][0]["id"] == "sim-camera-01"
    assert json.loads(tools["camera_status"].handler({"camera_id": "sim-camera-01"}))["connected"] is True
    assert "trigger" in json.loads(tools["signal_read"].handler({"camera_id": "sim-camera-01"}))["io"]
    assert json.loads(tools["signal_write"].handler({
        "camera_id": "sim-camera-01", "signal": "plc_ok", "value": False
    }))["io"]["plc_ok"] is False
    snap_id = json.loads(tools["device_snapshot"].handler({}))["snapshot_id"]
    assert json.loads(tools["signal_write"].handler({
        "camera_id": "sim-camera-01", "signal": "plc_ok", "value": True
    }))["io"]["plc_ok"] is True
    assert "sim-camera-01" in json.loads(tools["device_restore"].handler({"snapshot_id": snap_id}))["restored"]
    assert json.loads(tools["signal_read"].handler({"camera_id": "sim-camera-01"}))["io"]["plc_ok"] is False

    # 后台采集
    agent.llm.script.extend([
        {"tool_calls": [{"name": "camera_capture", "args": {
            "camera_id": "sim-camera-01", "count": 1, "background": True
        }}]},
        "已提交",
    ])
    agent.chat("后台采集")
    last_tool = [m["content"] for m in agent.messages if m.get("role") == "tool"][-1]
    job = json.loads(last_tool)
    assert job["ok"] is True and job["job_id"]
    done = agent.jobs.wait(job["job_id"], owner="default", timeout=5)
    assert done.status == "succeeded" and done.result["acquisition_id"]


def test_camera_policy_and_server_routes(tmp_path):
    from luna_industrial.industrial.policy import RISK_COMPUTE, RISK_PRODUCTION, risk_for

    assert risk_for("camera_capture")["level"] == RISK_COMPUTE
    assert risk_for("signal_write")["level"] == RISK_PRODUCTION
    assert risk_for("camera_list")["confirm"] is False

    app = build_app(data_dir=tmp_path / "data", llm=FakeLLM([]))
    client = TestClient(app)
    pid = client.post("/api/projects", json={"name": "P"}).json()["project"]["id"]
    client.post("/api/projects/switch", json={"project_id": pid})
    cams = client.get("/api/cameras").json()["cameras"]
    assert cams[0]["id"] == "sim-camera-01"
    assert client.get("/api/cameras/sim-camera-01/status").json()["status"]["connected"] is True
    r = client.post("/api/cameras/sim-camera-01/capture", json={"project_id": pid, "count": 2})
    assert r.status_code == 400  # 缺少显式 confirm
    r = client.post("/api/cameras/sim-camera-01/capture", json={
        "project_id": pid, "count": 2, "model_id": "builtin-anomaly-v1", "confirm": True
    })
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["ok"] is True and len(data["files"]) == 2 and data["run_id"]
    assert client.get(f"/api/projects/{pid}/acquisitions").json()["acquisitions"][0]["acquisition_id"] == data["acquisition_id"]
    assert client.get(f"/api/acquisitions/{data['acquisition_id']}").json()["acquisition"]["camera_id"] == "sim-camera-01"
    snap = client.post("/api/devices/snapshot", json={"project_id": pid}).json()
    assert snap["snapshot_id"].startswith("snap_")
    assert client.get("/api/devices/snapshots").json()["snapshots"]
    assert client.post("/api/devices/restore", json={"snapshot_id": snap["snapshot_id"]}).status_code == 400
    assert client.post("/api/devices/restore", json={"snapshot_id": snap["snapshot_id"], "confirm": True}).status_code == 200


def test_capture_rejects_device_change_during_approval(tmp_path):
    def approve(name, args):
        agent.acquisition._configs[0]["enabled"] = False
        return True

    agent = IndustrialAgent(llm=FakeLLM([]), data_dir=tmp_path, confirm=approve)
    agent.set_current_project(agent.projects.create("demo").id)
    calls = []
    agent.tool_map["camera_capture"].handler = calls.append
    result = agent._execute_tool("camera_capture", {"camera_id": "sim-camera-01", "count": 1})
    assert "执行环境或权限已变化" in result and not calls
