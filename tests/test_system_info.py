import json
import time

from _fakes import FakeLLM
from luna_industrial.engine.jobs import Job
from luna_industrial.industrial.adapters.camera.webcam import WebcamCameraAdapter
from luna_industrial.industrial.agent import IndustrialAgent
from luna_industrial.industrial.mcp.client import MCPServer
from luna_industrial.industrial.server import build_app


def status(agent, **args):
    return json.loads(agent.tool_map["system_status"].handler(args))


def test_overview_and_phase_via_tool_loop(tmp_path):
    llm = FakeLLM([
        {"tool_calls": [{"name": "system_overview", "args": {}}]},
        {"tool_calls": [{"name": "system_status", "args": {"section": "tools"}}]},
        "done",
    ])
    agent = IndustrialAgent(llm=llm, data_dir=tmp_path, phase="plan")
    assert "VisionRunner 使用模型注册表" not in agent.system_prompt
    for name in ("system_overview", "system_status"):
        assert agent.tool_map[name].readonly and not agent.tool_map[name].requires_confirmation()
    agent.chat("画出露娜架构，列出当前工具")
    results = [m["content"] for m in agent.messages if m["role"] == "tool"]
    assert "AgentCore" in results[0] and "VisionRunner" in results[0]
    assert "vision_run" not in json.loads(results[1])["tools"]["registered"]
    agent.set_phase("execute")
    assert "vision_run" in status(agent, section="tools")["tools"]["registered"]


def test_status_is_scoped_and_does_not_expose_payloads(tmp_path):
    agent = IndustrialAgent(llm=FakeLLM(), data_dir=tmp_path)
    agent.llm.config.api_key = "private-value"
    assert not status(agent, section="project")["project"]["open"]
    project = agent.projects.create("private-value", {})
    agent.set_current_project(project.id)
    agent.todo_list.update([{"content": "private-value", "status": "doing"}])
    for key, owner, pid in [("ok", agent.user_id, project.id), ("other", "else", project.id),
                            ("wrong", agent.user_id, "else")]:
        agent.jobs._jobs[key] = Job(id=key, owner=owner, kind="training", message="private-value",
                                    metadata={"project_id": pid})
    data = status(agent, project_id="else", user_id="else")
    assert data["project"]["id"] == project.id
    assert data["tasks"]["session_todos"] == {"doing": 1}
    assert [j["id"] for j in data["tasks"]["active_jobs"]] == ["ok"]
    assert data["model"]["model"] == "fake-model"
    assert data["skills"][0]["scope"] == "builtin"
    assert "builtin-anomaly-v1" in {m["id"] for m in data["vision"]}
    assert "private-value" not in json.dumps(data)
    assert "error" in status(agent, section="../config")


def test_status_does_not_probe_or_expose_secrets(tmp_path, monkeypatch):
    app = build_app(data_dir=tmp_path, llm=FakeLLM())
    agent = app.state.agent
    service = app.state.search_service
    service._set("failed", "private-value")
    agent.mcp.upsert(MCPServer("test", "test", "https://example.invalid/private-value", token_ref="private-value"))
    def forbidden(*args):
        raise AssertionError("unexpected probe")
    monkeypatch.setattr(service, "_probe", forbidden)
    monkeypatch.setattr(agent.mcp, "is_available", forbidden)
    assert status(agent, section="mcp")["mcp"][0]["cached_health"] == "unchecked"
    agent.mcp._health["test"] = (time.monotonic() - 3600, True)
    data = status(agent)
    assert data["search"]["supervisor_state"] == "failed"
    assert data["mcp"][0]["cached_health"] == "stale"
    assert "private-value" not in json.dumps(data)
    service._set("external")
    assert status(agent, section="search")["search"]["supervisor_state"] == "external"


def test_passive_status_never_opens_camera_or_reads_plc(tmp_path, monkeypatch):
    agent = IndustrialAgent(llm=FakeLLM(), data_dir=tmp_path)
    camera = WebcamCameraAdapter("cam")
    calls = []

    def probe():
        calls.append(True)
        return True

    monkeypatch.setattr(camera, "_probe", probe)
    monkeypatch.setattr(agent.acquisition, "_configs", [{"id": "cam", "type": "webcam"}])
    monkeypatch.setattr(agent.acquisition, "_adapters", {"cam": camera})
    for adapter in agent.trigger._adapters.values():
        monkeypatch.setattr(adapter, "get_status", probe)
    data = status(agent)
    assert data["cameras"][0]["observed_connected"] is None
    assert data["plcs"][0]["observed_connected"] is True
    assert not calls
    assert not (tmp_path / "skills").exists()


def test_status_is_lazy_and_failure_is_local(tmp_path, monkeypatch):
    agent = IndustrialAgent(llm=FakeLLM(), data_dir=tmp_path)
    calls = []
    def broken(*, passive):
        assert passive
        calls.append(True)
        raise RuntimeError("private-value")
    monkeypatch.setattr(agent.acquisition, "list_cameras", broken)
    assert set(status(agent, section="model")) == {"observed_at", "model"}
    assert not calls
    data = status(agent)
    assert calls and data["cameras"]["state"] == "unknown"
    assert isinstance(data["plcs"], list)
    assert "private-value" not in json.dumps(data)
