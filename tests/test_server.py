"""HTTP 服务：健康、项目/方案/执行/MCP 路由、SSE 对话与审批 fail-closed。"""

from __future__ import annotations

import json
import threading
import time

from fastapi.testclient import TestClient

from luna_industrial.industrial.server import build_app

from _fakes import FakeLLM


def _client(tmp_path, script=None, confirm=None):
    app = build_app(data_dir=tmp_path / "data", llm=FakeLLM(script or []))
    return TestClient(app), app


def test_health_info_and_static(tmp_path):
    client, _ = _client(tmp_path)
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["ok"] is True
    info = client.get("/api/info").json()
    assert info["name"] == "露娜工业智能体"
    assert any(m["id"] == "builtin-anomaly-v1" for m in info["models"])
    page = client.get("/")
    assert page.status_code == 200 and "露娜工业智能体" in page.text


def test_project_solution_run_routes(tmp_path):
    client, app = _client(tmp_path)
    r = client.post("/api/projects", json={"name": "连接器", "spec": {"workpiece": "端子"}})
    assert r.status_code == 200
    pid = r.json()["project"]["id"]
    assert client.post("/api/projects/switch", json={"project_id": pid}).status_code == 200
    assert client.get("/api/info").json()["current_project_id"] == pid
    mem = client.post(f"/api/projects/{pid}/memory", json={"section": "已验证结论", "text": "run_x: 召回 0.96"}).json()
    assert "run_x" in mem["memory"]
    assert "run_x" in client.get(f"/api/projects/{pid}/memory").json()["memory"]

    sol = client.post("/api/solutions", json={
        "project_id": pid,
        "name": "方案A",
        "spec": {"model": {"id": "builtin-anomaly-v1"}, "params": {"score_threshold": 0.5}},
    }).json()["solution"]
    sid = sol["id"]
    ver = client.patch(f"/api/solutions/{sid}", json={"patch": {"params": {"score_threshold": 0.6}}, "reason": "调参"}).json()["version"]
    assert ver["version"] == 2
    diff = client.get(f"/api/solutions/{sid}/diff", params={"v1": 1, "v2": 2}).json()
    assert any(c["path"] == "params.score_threshold" for c in diff["changes"])
    preview = client.get(f"/api/solutions/{sid}/preview").json()
    assert preview["version"] == 2
    exported = client.post(f"/api/solutions/{sid}/export", json={}).json()
    assert exported["ok"] is True and exported["verified_by_run"] is None
    assert client.get("/api/audit").json()["items"] is not None
    assert "summary" in client.get("/api/usage").json()


def test_chat_sse_streams_text(tmp_path):
    client, app = _client(tmp_path, script=["你好，这是工业智能体。"])
    app.state.agent.projects.create("P")
    with client.stream("POST", "/api/chat", json={"message": "hi"}) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())
    assert "event: text" in body
    assert "你好，这是工业智能体。" in body
    assert "event: done" in body


def test_frontend_dist_served_when_built(tmp_path):
    import re
    from pathlib import Path

    import pytest

    dist = Path(__file__).resolve().parents[1] / "frontend" / "dist" / "index.html"
    if not dist.is_file():
        pytest.skip("frontend/dist 未构建")
    client, _ = _client(tmp_path)
    r = client.get("/")
    assert r.status_code == 200 and 'id="root"' in r.text
    m = re.search(r'/assets/[^"]+\.js', r.text)
    assert m is not None
    asset = client.get(m.group(0))
    assert asset.status_code == 200 and len(asset.content) > 1000
    # SPA 回退不吞掉未知 API
    assert client.get("/some/client/route").status_code == 200
    assert client.get("/api/no-such-route").status_code == 404


def test_concurrent_chat_rejected_for_same_user(tmp_path):
    entered, release = threading.Event(), threading.Event()

    def block(_messages):
        entered.set()
        assert release.wait(5)
        return "完成"

    app = build_app(data_dir=tmp_path / "data", llm=FakeLLM([block]))
    client = TestClient(app)
    pid = client.post("/api/projects", json={"name": "P"}).json()["project"]["id"]
    assert client.post("/api/projects/switch", json={"project_id": pid}).status_code == 200
    result: dict[str, object] = {}

    def first():
        with client.stream("POST", "/api/chat", json={"message": "第一轮"}) as resp:
            result["status"] = resp.status_code
            result["body"] = "".join(resp.iter_text())

    th = threading.Thread(target=first)
    th.start()
    try:
        for _ in range(200):
            if entered.is_set():
                break
            time.sleep(0.01)
        assert entered.is_set()
        second = client.post("/api/chat", json={"message": "并发第二轮"})
        assert second.status_code == 409
    finally:
        release.set()
        th.join(timeout=5)
    assert result["status"] == 200
    # 首轮结束后释放占用
    with client.stream("POST", "/api/chat", json={"message": "再来一轮"}) as resp:
        assert resp.status_code == 200


def test_confirm_route_unknown_fails_closed(tmp_path):
    client, _ = _client(tmp_path)
    r = client.post("/api/confirm", json={"id": "no-such", "approved": True})
    assert r.status_code == 404


def test_mcp_routes_and_session_routes(tmp_path):
    client, app = _client(tmp_path)
    pid = client.post("/api/projects", json={"name": "P"}).json()["project"]["id"]
    client.post("/api/projects/switch", json={"project_id": pid})
    saved = client.post("/api/mcp", json={
        "id": "cloud", "name": "cloud", "url": "http://127.0.0.1:9/mcp", "token_ref": "env:MCP_TOKEN"
    })
    assert saved.status_code == 200
    listing = client.get("/api/mcp").json()["servers"]
    assert listing[0]["id"] == "cloud"
    test_res = client.post("/api/mcp/cloud/test").json()
    assert test_res["ok"] is False  # 无 mcp SDK / 不可达时明确失败
    # 会话保存/列表
    sess = client.post("/api/sessions", json={"project_id": pid, "name": "快照1"}).json()["session"]
    items = client.get("/api/sessions", params={"project_id": pid}).json()["sessions"]
    assert any(i["id"] == sess["id"] for i in items)
    assert client.post(f"/api/sessions/{sess['id']}/load", json={"project_id": pid}).status_code == 200
    exported = client.get(f"/api/sessions/{sess['id']}/export", params={"project_id": pid})
    assert exported.status_code == 200 and "快照1" in exported.text


def test_session_export_markdown_includes_reasoning_tools_and_images(tmp_path):
    client, app = _client(tmp_path)
    pid = client.post("/api/projects", json={"name": "P"}).json()["project"]["id"]
    client.post("/api/projects/switch", json={"project_id": pid})
    app.state.agent.messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "这是什么？"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "reasoning_content": "先看图，再用搜索确认。",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "web_search", "arguments": "{\"query\":\"star fort\"}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "{\"results\": []}"},
        {"role": "system", "content": "内部纠正提示"},
        {"role": "assistant", "content": "这是星形要塞。\n\n![示意图](/api/projects/p/files/drawings/a.png)"},
    ]
    sess = client.post("/api/sessions", json={"project_id": pid, "name": "棱堡案例"}).json()["session"]
    res = client.get(f"/api/sessions/{sess['id']}/export", params={"project_id": pid})
    assert res.status_code == 200
    text = res.text
    assert "# 会话：棱堡案例" in text
    assert "这是什么？" in text and "base64 数据已省略" in text
    assert "data:image" not in text
    assert "### 思考过程" in text and "先看图，再用搜索确认。" in text
    assert "### 工具调用 `web_search`" in text and "### 工具结果 `web_search`" in text
    assert "内部纠正提示" not in text
    assert "http://testserver/api/projects/p/files/drawings/a.png" in text

def test_project_and_session_context_remain_consistent(tmp_path):
    client, app = _client(tmp_path)
    agent = app.state.agent
    first = agent.projects.create("A")
    second = agent.projects.create("B")
    agent.set_current_project(first.id)
    agent.messages = [{"role": "user", "content": "A"}]
    messages = [{"role": "user", "content": "B"}]
    sid = agent.sessions.save(second.id, "B", messages=messages)["id"]
    url = f"/api/sessions/{sid}/load"
    body = {"project_id": second.id}
    assert client.post(url, json=body).status_code == 409
    assert client.post("/api/sessions", json=body).status_code == 409
    assert agent.current_project_id == first.id and agent.messages[0]["content"] == "A"
    agent.set_current_project(second.id)
    agent._session_approvals.add("previous")
    agent._compaction_summary = "previous"
    with agent._chat_lock:
        assert client.post(url, json=body).status_code == 409
    assert client.post(url, json=body).status_code == 200
    assert agent.messages == messages
    assert not agent._session_approvals and not agent._compaction_summary


def test_evaluation_and_sample_history(tmp_path):
    from PIL import Image

    client, app = _client(tmp_path)
    ag = app.state.agent
    pid = ag.projects.create("samples").id
    ws = ag.projects.workspace(pid)
    img = ws / "a.png"
    Image.new("RGB", (160, 160), "gray").save(img)
    original = img.read_bytes()

    def run():
        return ag.vision.run(project_id=pid, images=["a.png"], model_id="builtin-anomaly-v1")

    rid = run()
    url = f"/api/runs/{rid}"
    entry = ag.feedback.add_regression(pid, sample="a.png", expected_verdict="NG")
    sid = entry["sample_id"]
    assert client.get(f"/api/projects/{pid}/samples/{sid}").json()["sample"]["file"] == "a.png"
    other = ag.projects.create("other").id
    assert client.get(f"/api/projects/{other}/samples/{sid}").status_code == 404
    assert client.get(url + "/samples/-1").status_code == 404
    Image.new("RGB", (160, 160), "white").save(img)
    second = run()
    assert ag.vision.get_run(second).results[0]["sample_id"] != sid
    stale = client.post(f"/api/runs/{second}/regression-eval").json()
    assert stale["stale"] == ["a.png"] and stale["matched"] == 0 and stale["accuracy"] is None
    img.unlink()
    assert client.get(url + "/samples/0").content == original
    reg = client.post(url + "/regression-eval").json()
    assert reg["fn"] == 1 and reg["false_negative_rate"] == 1 and reg["false_positive_rate"] is None
    path = ws / "labels.json"
    api = url + "/evaluations"

    def evaluate():
        return client.post(api, json={"truth_path": path.name})

    for invalid in ('{}', '{"a.png":"NG","a.png":"OK"}', '{"a.png":"OK","./a.png":"NG"}'):
        path.write_text(invalid)
        assert evaluate().status_code == 400
    path.write_text('{"a.png":"OK"}')
    first = evaluate().json()
    assert first["accuracy"] == 1 and first["evaluation_id"] == evaluate().json()["evaluation_id"]
    path.write_text('{"a.png":"NG","b.png":"OK"}')
    changed = evaluate().json()
    assert changed["coverage"] == 0.5 and changed["truth_hash"] != first["truth_hash"]
    path.unlink()
    history = client.get(api).json()["evaluations"]
    assert len(history) == 3
    assert next(r for r in history if r["id"] == first["evaluation_id"])["labels"] == {"a.png": "OK"}

def test_stale_chat_rejected_before_attachment_lookup(tmp_path):
    client, app = _client(tmp_path)
    ag = app.state.agent
    a = ag.projects.create("A").id
    b = ag.projects.create("B").id
    ag.set_current_project(b)
    for stale in (a, None):
        response = client.post("/api/chat", json={
            "message": "inspect", "project_id": stale, "attachments": ["missing"],
        })
        assert response.status_code == 409
    assert not ag.llm.calls and not ag.messages
    response = client.post("/api/chat", json={"message": "inspect", "project_id": b})
    assert '"ok": true' in response.text and b in response.text
    assert len(ag.llm.calls) == 1


def test_switch_after_acceptance_does_not_run_old_turn(tmp_path, monkeypatch):
    client, app = _client(tmp_path)
    ag = app.state.agent
    a = ag.projects.create("A").id
    b = ag.projects.create("B").id
    ag.set_current_project(a)
    original = ag.stream

    def switch_then_stream(*args, **kwargs):
        ag.set_current_project(b)
        yield from original(*args, **kwargs)

    monkeypatch.setattr(ag, "stream", switch_then_stream)
    response = client.post("/api/chat", json={"message": "inspect A", "project_id": a})
    assert "event: error" in response.text and '"ok": false' in response.text
    assert not ag.llm.calls and not ag.messages
    assert ag.current_project_id == b


def test_stream_setup_runs_under_lock_and_failure_ends_stream(tmp_path):
    _, app = _client(tmp_path)
    ag = app.state.agent

    def guard():
        assert ag._chat_lock.locked()
        raise RuntimeError("context changed")

    assert list(ag.stream("test", thread_setup=guard, timeout=2)) == [("error", "context changed")]
    assert not ag._chat_lock.locked()
    assert not ag.messages and not ag.llm.calls


def test_busy_switch_preserves_project_history(tmp_path):
    client, app = _client(tmp_path)
    ag = app.state.agent
    a = ag.projects.create("A").id
    b = ag.projects.create("B").id
    ag.set_current_project(a)
    ag.chat("inspect")
    history = list(ag.messages)
    with ag._chat_lock:
        response = client.post("/api/projects/switch", json={"project_id": b})
    assert response.status_code == 409
    assert ag.current_project_id == a and ag.messages == history


def test_stale_solution_and_feedback_writes_are_rejected(tmp_path):
    client, app = _client(tmp_path)
    ag = app.state.agent
    pid = ag.projects.create("concurrent").id
    sid = ag.solutions.create(pid, "trial").id
    url = f"/api/solutions/{sid}"
    with client:
        body = {"patch": {"score": 1}, "expected_version": 1}
        assert client.patch(url, json=body).status_code == 200
        assert client.patch(url, json=body).status_code == 409
        assert client.patch(url, json={**body, "expected_version": True}).status_code == 400
        assert client.post(url + "/rollback", json={"version": 1, "expected_version": 1}).status_code == 409
        assert client.get(url).json()["solution"]["version"] == 2
        assert client.post(url + "/rollback", json={"version": 1, "expected_version": 2}).status_code == 200

        fb = ag.feedback.create(pid, kind="other")
        url = f"/api/feedback/{fb['id']}/status"
        res = client.post(url, json={"status": "verified", "expected_revision": 0})
        assert res.json()["feedback"]["revision"] == 1
        assert client.post(url, json={"status": "closed", "expected_revision": 0}).status_code == 409
        assert ag.feedback.get(fb["id"])["status"] == "verified"
        assert client.post(url, json={"status": "closed"}).status_code == 200
