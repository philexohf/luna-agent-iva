import json
import time

import pytest

from _fakes import FakeLLM
from luna_industrial.engine.jobs import Job
from luna_industrial.industrial.agent import IndustrialAgent
from luna_industrial.industrial.mcp.client import LocalSearchClient, MCPServer
from luna_industrial.industrial.search_service import SearchService
from luna_industrial.industrial.server import build_app
from luna_industrial.industrial.vision.models import VisionModel


def diagnose(agent, target="all", **kwargs):
    return json.loads(agent.tool_map["system_diagnose"].handler({"target": target, **kwargs}))


def test_plan_chat_missing_route(tmp_path):
    llm = FakeLLM([{"tool_calls": [{"name": "system_diagnose", "args": {"target": "search"}}]}, "done"])
    agent = IndustrialAgent(llm=llm, data_dir=tmp_path, phase="plan")
    tool = agent.tool_map["system_diagnose"]
    assert tool.readonly and not tool.requires_confirmation()
    agent.chat("为什么不能搜索？")
    result = json.loads(next(m["content"] for m in agent.messages if m["role"] == "tool"))
    assert result["findings"][0]["code"] == "missing"
    assert set(result["evidence"]) == {"observed_at", "search"}
    assert "error" in diagnose(agent, "restart")


@pytest.mark.parametrize("occupied", [False, True])
def test_startup_evidence_is_separate_from_current_preflight(tmp_path, monkeypatch, occupied):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    app = build_app(data_dir=tmp_path, llm=FakeLLM())
    agent = app.state.agent
    agent.mcp.upsert(MCPServer("luna_search", "alias", LocalSearchClient.URL))
    key = tmp_path / "test.json"
    calls = []
    service = SearchService(key_file=key, probe=lambda: calls.append("probe") or ("occupied" if occupied else None))
    app.state.search_service = service
    service.start_async()
    service.wait(3)
    key.write_text(json.dumps({"keys": {"tavily": "private-value"}}))
    monkeypatch.setattr(agent.mcp, "is_available", lambda *_: calls.append("mcp"))
    report = diagnose(agent, "search")
    info = report["evidence"]["supervisor"]
    assert info["key_preflight"] is True
    assert info["failure_code"] == ("port_occupied" if occupied else "key_preflight_failed")
    assert report["evidence"]["search"]["tool"] == "mcp__alias__web_search"
    assert "failed" in {f["code"] for f in report["findings"]}
    assert calls == ["probe"]
    assert "private-value" not in json.dumps(report)
    service._set("failed", "private-value", code="process_exited")
    assert "private-value" not in json.dumps(diagnose(agent, "search"))


@pytest.mark.parametrize("enabled,local", [(True, False), (False, True)])
def test_remote_or_disabled_search_skips_local_checks(tmp_path, enabled, local):
    agent = IndustrialAgent(llm=FakeLLM(), data_dir=tmp_path)
    calls = []
    agent.search_diagnostics = lambda: calls.append("unexpected")
    url = LocalSearchClient.URL if local else "https://example.invalid/private-value"
    agent.mcp.upsert(MCPServer("luna_search", "search", url, enabled=enabled, allow=[]))
    agent.mcp._health["luna_search"] = (time.monotonic() - 9999, True)
    result = diagnose(agent, "search")
    codes = {f["code"] for f in result["findings"]}
    assert codes == ({"restricted", "unverified"} if enabled else {"disabled"})
    assert not calls and "private-value" not in json.dumps(result)


def test_passive_devices_vision_and_job_isolation(tmp_path, monkeypatch):
    agent = IndustrialAgent(llm=FakeLLM(), data_dir=tmp_path)
    pid = agent.projects.create("test", {}).id
    agent.set_current_project(pid)
    for key, uid, project in [("visible", agent.user_id, pid), ("other", "else", pid), ("wrong", agent.user_id, "other")]:
        agent.jobs._jobs[key] = Job(id=key, owner=uid, kind="training", status="failed",
                                    metadata={"project_id": project}, error="private-value")
    agent.vision.registry.upsert_model(VisionModel(id="missing", name="test", framework="custom",
                                                  path=str(tmp_path / "private-value")))
    def broken(*, passive):
        assert passive
        raise RuntimeError("private-value")
    monkeypatch.setattr(agent.acquisition, "list_cameras", broken)
    agent.trigger._adapters["sim-plc-01"].connected = False
    report = diagnose(agent, user_id="else", project_id="other")
    assert [j["id"] for j in report["evidence"]["tasks"]["recent"]] == ["visible"]
    assert {"failed", "unavailable", "unknown", "disconnected"} <= {f["code"] for f in report["findings"]}
    assert "private-value" not in json.dumps(report)
    assert "tasks" not in diagnose(agent, "devices")["evidence"]
