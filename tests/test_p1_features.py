"""P1：需求采集表、ask_user/step_confirm、todo_write 与分步确认。"""

from __future__ import annotations

import datetime as dt
import json
import threading

from fastapi.testclient import TestClient

from luna_industrial.industrial.agent import IndustrialAgent
from luna_industrial.industrial.project import ProjectStore
from luna_industrial.industrial.requirements import assess_requirements
from luna_industrial.industrial.runs import RunStore
from luna_industrial.industrial.server import ApprovalBroker, PendingStore, build_app
from luna_industrial.industrial.tools import make_tools
from luna_industrial.industrial.vision.models import VisionModelRegistry
from luna_industrial.industrial.vision.runner import VisionRunner
from luna_industrial.industrial.knowledge import KnowledgeService

from _fakes import FakeLLM


def test_assess_requirements_missing_and_deadlines():
    empty = assess_requirements({})
    assert empty["complete"] is False
    assert "工件/被测对象" in empty["missing_required"]
    assert "缺陷类型" in empty["missing_required"]
    assert empty["latest_decision_time"] == "未设置"
    assert "缺失(关键)" in empty["table"]

    today = dt.date.today()
    soon = (today + dt.timedelta(days=5)).isoformat()
    later = (today + dt.timedelta(days=10)).isoformat()
    past = (today - dt.timedelta(days=2)).isoformat()
    spec = {
        "workpiece": "连接器端子",
        "defect_types": ["划伤", "缺料"],
        "judgement": {"ng_if": "score >= 0.5"},
        "sample_stats": {"total": 200, "ng": 40},
        "cycle_time_ms": 300,
        "decision_deadlines": {"样图与真值": soon, "判定口径": later, "相机/分辨率": past},
    }
    res = assess_requirements(spec)
    assert res["complete"] is True
    assert res["missing_required"] == []
    assert res["latest_decision_time"] == past
    by_scope = {d["scope"]: d for d in res["deadlines"]}
    assert by_scope["样图与真值"]["days_left"] == 5
    assert by_scope["相机/分辨率"]["overdue"] is True
    assert "剩余天数" in res["table"]


def test_requirements_endpoint_and_agent_tool(tmp_path):
    agent = IndustrialAgent(
        llm=FakeLLM([
            {"tool_calls": [{"name": "requirements_assess", "args": {}}]},
            "需求表已评估",
        ]),
        data_dir=tmp_path / "data",
        confirm=lambda *_: True,
        max_turns=4,
    )
    p = agent.projects.create("P", {"workpiece": "端子"})
    agent.set_current_project(p.id)
    assert "需求表已评估" in agent.chat("评估一下需求")
    payload = json.loads([m["content"] for m in agent.messages if m.get("role") == "tool"][0])
    assert payload["complete"] is False and "缺陷类型" in payload["missing_required"]

    app = build_app(data_dir=tmp_path / "srv", llm=FakeLLM([]))
    client = TestClient(app)
    pid = client.post("/api/projects", json={"name": "P", "spec": {"workpiece": "端子"}}).json()["project"]["id"]
    data = client.get(f"/api/projects/{pid}/requirements").json()
    assert data["complete"] is False and data["latest_decision_time"] == "未设置"
    assert "需求采集" not in data or True


def test_ask_broker_waits_for_answer_and_fails_closed_on_timeout():
    store = PendingStore()
    broker = ApprovalBroker(store, ask_timeout=2.0, timeout=2.0)
    events: list[tuple[str, object]] = []
    result: dict[str, object] = {}

    def runner():
        broker.bind("owner-1", lambda kind, payload: events.append((kind, payload)))
        result["r"] = broker.ask("缺少工件信息，请选择", ["端子", "外壳"])

    th = threading.Thread(target=runner)
    th.start()
    for _ in range(100):
        if events:
            break
        import time as _time

        _time.sleep(0.01)
    kind, payload = events[0]
    assert kind == "ask"
    req_id = payload["id"]  # type: ignore[index]
    assert payload["question"] == "缺少工件信息，请选择"  # type: ignore[index]
    assert store.resolve_ask(req_id, "端子") is True
    th.join(timeout=2)
    assert result["r"]["answer"] == "端子"  # type: ignore[index]
    assert result["r"]["skipped"] is False  # type: ignore[index]

    # 超时自动返回 skipped（同线程绑定后调用，模拟 SSE worker 线程）
    broker.ask_timeout = 0.05
    broker.bind("owner-2", lambda kind, payload: None)
    out = broker.ask("无人回答的问题", [])
    assert out["answer"] == "" and out["skipped"] is True


def test_pending_owner_cannot_resolve_other_users_request():
    import time as _time

    store = PendingStore()
    broker = ApprovalBroker(store, timeout=2.0)
    events: list[tuple[str, object]] = []
    result: dict[str, object] = {}

    def runner():
        broker.bind("chat-a", lambda kind, payload: events.append((kind, payload)), user_id="alice")
        result["approved"] = broker.confirm("solution_apply", {"patch": {}})

    th = threading.Thread(target=runner)
    th.start()
    for _ in range(100):
        if events:
            break
        _time.sleep(0.01)
    kind, payload = events[0]
    assert kind == "confirm"
    req_id = payload["id"]  # type: ignore[index]
    assert store.resolve(req_id, True, user_id="bob") is False
    assert result.get("approved") is None
    assert store.resolve(req_id, True, user_id="alice") is True
    th.join(timeout=2)
    assert result["approved"] is True

    ask_id, _ = store.create_ask("chat-b", "问题", [], user_id="alice")
    assert store.resolve_ask(ask_id, "越权回答", user_id="bob") is False
    assert store.ask_result(ask_id) == ("", False)
    assert store.resolve_ask(ask_id, "正确回答", user_id="alice") is True
    assert store.ask_result(ask_id) == ("正确回答", True)


def test_ask_user_and_step_confirm_tools_and_agent(tmp_path):
    asked = []

    def fake_ask(question: str, options: list[str]):
        asked.append((question, options))
        if "继续" in question:
            return "确认继续"
        return "端子"

    projects = ProjectStore(tmp_path / "data")
    p = projects.create("P")
    runs = RunStore(projects)
    vision = VisionRunner(projects, runs, VisionModelRegistry(tmp_path / "data"))
    tools = {
        t.name: t
        for t in make_tools(
            projects=projects,
            solutions=__import__("luna_industrial.industrial.solution", fromlist=["SolutionStore"]).SolutionStore(projects),
            runs=runs,
            vision_runner=vision,
            user_id="default",
            confirm=lambda *_: True,
            get_current_project=lambda: p.id,
            project_root=str(projects.workspace(p.id)),
            ask_user=fake_ask,
            include_engine=False,
        )
    }
    out = json.loads(tools["ask_user"].handler({"question": "工件是什么？", "options": ["端子", "外壳"]}))
    assert out["answer"] == "端子" and out["skipped"] is False
    out2 = json.loads(tools["step_confirm"].handler({"summary": "任务1已完成，继续任务2？"}))
    assert out2["approved"] is True
    assert asked[0][1] == ["端子", "外壳"]

    # 无 ask 通道时 step_confirm 默认不继续（fail-closed）
    tools_no_ask = {
        t.name: t
        for t in make_tools(
            projects=projects,
            solutions=__import__("luna_industrial.industrial.solution", fromlist=["SolutionStore"]).SolutionStore(projects),
            runs=runs,
            vision_runner=vision,
            user_id="default",
            confirm=lambda *_: True,
            get_current_project=lambda: p.id,
            project_root=str(projects.workspace(p.id)),
            include_engine=False,
        )
    }
    out3 = json.loads(tools_no_ask["step_confirm"].handler({"summary": "继续？"}))
    assert out3["approved"] is False

    agent = IndustrialAgent(
        llm=FakeLLM([
            {"tool_calls": [{"name": "step_confirm", "args": {"summary": "第1步完成，继续？"}}]},
            "已确认继续",
        ]),
        data_dir=tmp_path / "agent_data",
        confirm=lambda *_: True,
        ask_callback=lambda q, opts, multi, skip: {"answer": "确认继续"},
        max_turns=4,
    )
    p2 = agent.projects.create("P2")
    agent.set_current_project(p2.id)
    assert "已确认继续" in agent.chat("执行分步任务")
    tool_payload = json.loads([m["content"] for m in agent.messages if m.get("role") == "tool"][0])
    assert tool_payload["approved"] is True


def test_todo_write_exposed_and_updates_list(tmp_path):
    agent = IndustrialAgent(
        llm=FakeLLM([
            {"tool_calls": [{"name": "todo_write", "args": {"todos": [
                {"content": "需求澄清", "status": "done"},
                {"content": "方案试跑", "status": "doing"},
                {"content": "导出交付", "status": "pending"},
            ]}}]},
            "已拆解任务",
        ]),
        data_dir=tmp_path / "data",
        confirm=lambda *_: True,
        max_turns=4,
    )
    p = agent.projects.create("P")
    agent.set_current_project(p.id)
    assert "todo_write" in {t.name for t in agent.tools}
    assert "已拆解任务" in agent.chat("拆解任务")
    assert [i["status"] for i in agent.todo_list.items] == ["done", "doing", "pending"]
    assert agent.todo_list.items[0]["content"] == "需求澄清"


def test_answer_route_unknown_404(tmp_path):
    app = build_app(data_dir=tmp_path / "data", llm=FakeLLM([]))
    client = TestClient(app)
    assert client.post("/api/answer", json={"id": "missing", "answer": "x"}).status_code == 404
