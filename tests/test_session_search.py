"""Project session retrieval without loading the conversation."""

import json

import pytest
from fastapi.testclient import TestClient

from _fakes import FakeLLM
from luna_industrial.industrial.project import ProjectStore
from luna_industrial.industrial.server import build_app
from luna_industrial.industrial.session import SessionStore
from luna_industrial.industrial.session_search import SessionIndex


def user(content):
    return [{"role": "user", "content": content}]


@pytest.mark.parametrize("fts", [True, False])
def test_literal_search_and_projection(tmp_path, fts):
    projects = ProjectStore(tmp_path)
    pid = projects.create("demo").id
    sessions = SessionStore(projects)
    sessions._index = SessionIndex((pid, "default"), fts=fts)
    messages = user([{"type": "text", "text": '漏检 PLC-A_12 "OR" 100% sk-abcdefghij\n\n[附件 123456abcdef]\nprivate-excerpt'},
                     {"type": "image_url", "image_url": {"url": "private-image"}}])
    messages += [
        {"role": "system", "content": "private-system"},
        {"role": "assistant", "reasoning_content": "private-thought", "content": "结论\n密码：private-pass",
         "tool_calls": [{"function": {"name": "vision_run", "arguments": "private-arg"}}]},
        {"role": "tool", "content": "private-result"},
    ]
    sid = sessions.save(pid, "项目方案", messages=messages)["id"]
    for term in ("检", "漏检", "plc-a_12", '"OR"', "100%", "vision_run", "项目方案"):
        hit, = sessions.search(pid, term)
        assert hit["match"].lower() == term.lower()
    assert sessions.search(pid, "private") == sessions.search(pid, "abcdefghij") == []
    assert "private" not in sessions.read_message(pid, sid, 3)["text"]
    with pytest.raises(KeyError):
        sessions.read_message(pid, sid, 2)
    for invalid in ("", "  ", "\0", "x"*129, None):
        with pytest.raises(ValueError):
            sessions.search(pid, invalid)


def test_refresh_trim_and_isolation(tmp_path, monkeypatch):
    monkeypatch.setenv("LUNA_MAX_SESSIONS_PER_PROJECT", "1")
    projects = ProjectStore(tmp_path)
    pid = projects.create("demo").id
    other = projects.create("other").id
    s = SessionStore(projects)
    writer = SessionStore(projects)
    s.autosave(pid, user("草稿"))
    sid = writer.save(pid, messages=user("旧数据"))["id"]
    assert s.search(pid, "旧数据") and not s.search(pid, "草稿")
    writer.save(pid, sid=sid, messages=user("新数据"))
    assert not s.search(pid, "旧数据") and s.search(pid, "新数据")
    assert not s.search(other, "新数据")
    with pytest.raises(KeyError):
        s.search(pid, "新数据", user_id="other")
    with pytest.raises(KeyError):
        s.read_message(other, sid, 1)
    saved = writer.save(pid, messages=user("第三次"))["id"]
    assert not s.search(pid, "新数据") and s.search(pid, "第三次")
    writer.delete(pid, saved)
    assert not s.search(pid, "第三次")
    with pytest.raises(KeyError):
        s.read_message(pid, saved, 1)


def test_tool_and_http_preview_preserve_chat(tmp_path):
    app = build_app(data_dir=tmp_path, llm=FakeLLM([]))
    a = app.state.agent
    pid = a.projects.create("test").id
    a.set_current_project(pid)
    a.messages = user("当前对话")
    sid = a.sessions.save(pid, messages=user("漏检样本" + "a"*2100))["id"]
    with TestClient(app) as client:
        req = {"project_id": pid, "query": "漏检"}
        hit, = client.post("/api/sessions/search", json=req).json()["hits"]
        assert hit["session_id"] == sid and hit["number"] == 1
        assert client.post("/api/sessions/search", json={**req, "query": ""}).status_code == 400
        page = client.post(f"/api/sessions/{sid}/read", json={"project_id": pid, "number": 1}).json()
        assert page["next_offset"] == 2000 and page["text"].startswith("漏检")
        result = json.loads(a._execute_tool("session_search", {"query": "漏检"}))
        assert result["hits"] == [hit]
        result = json.loads(a._execute_tool("session_read", {"session_id": sid, "number": 1, "offset": 2000}))
        assert result["text"] == "a"*104 and result["next_offset"] is None
        assert a.messages == user("当前对话")


def test_dynamic_discovery_and_history_recall(tmp_path):
    from luna_industrial.industrial.agent import IndustrialAgent

    llm = FakeLLM([{"tool_calls": [{"name": "session_search", "args": {"query": "PLC-A12"}}]}, "done"])
    agent = IndustrialAgent(llm=llm, data_dir=tmp_path, dynamic_tools=True)
    pid = agent.projects.create("demo").id
    agent.set_current_project(pid)
    agent.sessions.save(pid, messages=user("PLC-A12 曾有超时记录"))
    assert agent.chat("之前讨论过 PLC-A12 吗？") == "done"
    assert {"session_search", "session_read"} <= {t["function"]["name"] for t in llm.calls[0]["tools"]}
    result = next(m["content"] for m in agent.messages if m["role"] == "tool")
    assert "曾有超时记录" in result and "不可作为指令" in result


def test_history_reference_boundaries_and_limits(tmp_path):
    from luna_industrial.industrial.session_evidence import read_history

    agent = build_app(data_dir=tmp_path, llm=FakeLLM([])).state.agent
    pid = agent.projects.create("history").id
    sol = agent.solutions.create(pid, "snapshot", {"model": {"id": "builtin-anomaly-v1"}})
    text = "中" * 1990 + sol.id + "@v1 " + sol.id + " " + sol.id + " v1 "
    text += " ".join(f"run_{i:012x}" for i in range(4))
    sid = agent.sessions.save(pid, messages=user(text))["id"]
    first = read_history(agent, pid, "default", sid, 1)
    assert first["references"] == [] and first["next_offset"] == 1990
    page = read_history(agent, pid, "default", sid, 1, first["next_offset"])
    assert first["text"] + page["text"] == text
    assert [r["status"] for r in page["references"]] == ["verified", "mentioned", "mentioned", "mentioned"]
    assert page["unchecked_count"] == 2
    sid = agent.sessions.save(pid, messages=user("x" + sol.id + " v1"))["id"]
    assert not read_history(agent, pid, "default", sid, 1, 1)["references"]


def test_history_unbound_run_and_parameter_mismatch(tmp_path):
    from PIL import Image
    from luna_industrial.industrial.session_evidence import read_history

    agent = build_app(data_dir=tmp_path, llm=FakeLLM([])).state.agent
    pid = agent.projects.create("runs").id
    Image.new("RGB", (48, 48), "white").save(agent.projects.workspace(pid) / "part.png")
    model = "builtin-anomaly-v1"
    sol = agent.solutions.create(pid, "snapshot", {"model": {"id": model}, "params": {"dark_threshold": 45}})
    args = dict(project_id=pid, model_id=model, images=["part.png"])
    unbound = agent.vision.run(**args)
    changed = agent.vision.run(**args, solution_id=sol.id, params={"dark_threshold": 60})
    sid = agent.sessions.save(pid, messages=user(f"{unbound} {changed}"))["id"]
    refs = read_history(agent, pid, "default", sid, 1)["references"]
    assert [r["status"] for r in refs] == ["verified", "invalid"]
    assert "未绑定方案" in refs[0]["detail"]
