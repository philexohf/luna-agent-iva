"""Resource budget and observability tests."""

from __future__ import annotations

import json
from types import SimpleNamespace

from fastapi.testclient import TestClient

from _fakes import FakeLLM
from luna_industrial.engine.budget import BudgetLimits, BudgetTracker
from luna_industrial.engine.meter import UsageRecord
from luna_industrial.industrial.agent import IndustrialAgent
from luna_industrial.industrial.server import build_app
from luna_industrial.industrial.task_runtime import ProjectTask


def _agent(tmp_path, *script, **kwargs):
    agent = IndustrialAgent(
        llm=FakeLLM(list(script)),
        data_dir=tmp_path,
        confirm=lambda *_: True,
        **kwargs,
    )
    project = agent.projects.create("demo")
    agent.set_current_project(project.id)
    return agent, project


def _tool_call(name="vision_models"):
    return {"tool_calls": [{"name": name, "args": {}}]}


def test_budget_limits_from_env(monkeypatch):
    monkeypatch.setenv("LUNA_BUDGET_MAX_REQUESTS", "4")
    monkeypatch.setenv("LUNA_BUDGET_MAX_TOKENS", "10000")
    monkeypatch.setenv("LUNA_BUDGET_MAX_TOOL_CALLS", "7")
    monkeypatch.setenv("LUNA_BUDGET_MAX_SECONDS", "30.5")
    monkeypatch.setenv("LUNA_BUDGET_MAX_COST", "0.25")
    monkeypatch.setenv("LUNA_BUDGET_INPUT_PRICE", "1.5")
    monkeypatch.setenv("LUNA_BUDGET_OUTPUT_PRICE", "3")
    limits = BudgetLimits.from_env()
    assert limits == BudgetLimits(
        max_requests=4, max_tokens=10000, max_tool_calls=7, max_seconds=30.5,
        max_cost=0.25, input_price_per_million=1.5, output_price_per_million=3.0,
    )


def test_budget_tracker_tokens_and_cost():
    usage = UsageRecord("p", "m", "chat", prompt_tokens=60, completion_tokens=40, total_tokens=100)
    tokens = BudgetTracker(BudgetLimits(max_tokens=100))
    tokens.record_usage(usage)
    assert "Token 用量上限" in (tokens.blocked_reason() or "")
    cost = BudgetTracker(BudgetLimits(
        max_cost=0.001, input_price_per_million=1000, output_price_per_million=1000,
    ))
    cost.record_usage(UsageRecord("p", "m", "chat", prompt_tokens=5, completion_tokens=5, total_tokens=10))
    assert cost.estimated_cost() == 0.01
    assert "估算费用上限" in (cost.blocked_reason() or "")


def test_request_budget_stops_before_next_model_call(tmp_path):
    agent, _ = _agent(tmp_path, _tool_call(), "should not run",
                      budget_limits=BudgetLimits(max_requests=1))
    answer = agent.chat("查看检测模型")
    assert "预算上限" in answer and "模型请求次数" in answer
    assert len(agent.llm.calls) == 1
    status = agent.budget_status()
    assert status["used"]["requests"] == 1
    assert "模型请求次数" in status["stop_reason"]
    events = agent._audit.query(days=1, limit=20, user_id="default")
    assert any(row["event_type"] == "budget_exceeded" for row in events)


def test_token_budget_stops_before_next_step(tmp_path):
    llm = FakeLLM()

    def first(_messages):
        llm.last_usage = UsageRecord("p", "m", "chat", prompt_tokens=600, completion_tokens=400,
                                     total_tokens=1000)
        return _tool_call()

    llm.script = [first, "should not run"]
    agent = IndustrialAgent(
        llm=llm, data_dir=tmp_path, confirm=lambda *_: True,
        budget_limits=BudgetLimits(max_tokens=1000),
    )
    project = agent.projects.create("demo")
    agent.set_current_project(project.id)
    answer = agent.chat("查看检测模型")
    assert "Token 用量上限" in answer
    assert len(llm.calls) == 1
    assert agent.budget_status()["used"]["total_tokens"] == 1000


def test_tool_call_budget_stops_before_next_step(tmp_path):
    agent, _ = _agent(tmp_path, _tool_call(), "should not run",
                      budget_limits=BudgetLimits(max_tool_calls=1))
    answer = agent.chat("查看检测模型")
    assert "工具调用次数上限" in answer
    assert len(agent.llm.calls) == 1
    assert agent.budget_status()["used"]["tool_calls"] == 1


def test_time_budget_stops_before_next_step(tmp_path, monkeypatch):
    from luna_industrial.engine import budget

    clock = [0.0]
    monkeypatch.setattr(budget, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    def slow(_messages):
        clock[0] += 0.05
        return _tool_call()

    agent, _ = _agent(tmp_path, slow, "should not run",
                      budget_limits=BudgetLimits(max_seconds=0.01))
    answer = agent.chat("查看检测模型")
    assert "任务时长上限" in answer
    assert len(agent.llm.calls) == 1


def test_task_budget_pauses_and_resume_resets_budget(tmp_path):
    agent, _ = _agent(tmp_path, _tool_call(), "done",
                      budget_limits=BudgetLimits(max_requests=1))
    answer = agent.chat("/task 2 查看检测模型")
    assert "预算上限" in answer
    task = ProjectTask(agent)
    task._load()
    assert task.data["state"] == "paused"
    assert task.data["pause_reason"] == "budget"
    assert task.snapshot()["pause_reason"] == "budget"
    assert agent.chat("/resume") == "done"
    task._load()
    assert task.data["state"] == "finished"
    assert not task.data.get("pause_reason")


def test_task_budget_accumulates_across_resume(tmp_path):
    agent, _ = _agent(
        tmp_path, _tool_call(), "done",
        budget_limits=BudgetLimits(max_requests=1),
        task_budget_limits=BudgetLimits(max_requests=2),
    )
    answer = agent.chat("/task 2 查看检测模型")
    assert "预算上限" in answer
    task = ProjectTask(agent)
    task._load()
    assert task.data["task_budget"]["requests"] == 1
    snapshot = task.snapshot()
    assert snapshot["task_budget"]["used"]["requests"] == 1
    assert snapshot["task_budget"]["remaining"]["requests"] == 1
    assert agent.chat("/resume") == "done"
    task._load()
    assert task.data["task_budget"]["requests"] == 2
    assert task.data["state"] == "finished"
    assert task.snapshot()["task_budget"]["remaining"]["requests"] == 0


def test_exhausted_task_budget_blocks_resume_without_model_call(tmp_path):
    agent, _ = _agent(
        tmp_path, _tool_call(), "never", "done",
        budget_limits=BudgetLimits(),
        task_budget_limits=BudgetLimits(max_requests=1),
    )
    answer = agent.chat("/task 2 查看检测模型")
    assert "预算上限" in answer
    task = ProjectTask(agent)
    task._load()
    assert task.data["pause_reason"] == "budget"
    assert task.data["task_budget"]["requests"] == 1
    calls = len(agent.llm.calls)
    blocked = agent.chat("/resume")
    assert "任务预算上限" in blocked and "模型请求次数" in blocked
    assert len(agent.llm.calls) == calls
    task._load()
    assert task.data["state"] == "paused"
    assert task.snapshot()["status_code"] == "task_budget"
    assert "累计预算已耗尽" in agent.chat("/task-status")
    assert "已取消" in agent.chat("/cancel-task")
    cancelled = task.snapshot()
    assert cancelled["status_code"] == "cancelled" and "pause_reason" not in cancelled
    step = task.store.list_steps(cancelled["id"])[0]
    assert step["status"] == step["error_class"] == "cancelled"
    assert step["finished_at"] == cancelled["finished_at"]


def test_task_endpoint_returns_budget_snapshot(tmp_path):
    app = build_app(data_dir=tmp_path / "data", llm=FakeLLM([_tool_call()]))
    agent = app.state.agent
    project = agent.projects.create("demo")
    agent.set_current_project(project.id)
    agent.chat("/task 1 查看检测模型")
    client = TestClient(app)
    task = client.get(f"/api/projects/{project.id}/task").json()["task"]
    assert task is not None
    assert task["task_budget"]["used"]["requests"] == 1
    assert task["task_budget"]["limits"]["max_requests"] == 0


def test_usage_and_system_status_expose_budget(tmp_path):
    app = build_app(data_dir=tmp_path / "data", llm=FakeLLM([]))
    client = TestClient(app)
    usage = client.get("/api/usage").json()
    assert "budget" in usage and "limits" in usage["budget"] and "used" in usage["budget"]
    assert "today" in usage
    agent = app.state.agent
    status = json.loads(agent.tool_map["system_status"].handler({"section": "budget"}))
    assert status["budget"]["used"]["requests"] == 0
    assert "max_requests" in status["budget"]["limits"]
    pid = agent.projects.create("demo").id
    assert client.get(f"/api/projects/{pid}/task").json()["task"] is None


def test_batch_tool_budget_preserves_all_replies(tmp_path):
    batch = {"tool_calls": [_tool_call()["tool_calls"][0] for _ in range(3)]}
    agent, _ = _agent(tmp_path, batch, budget_limits=BudgetLimits(max_tool_calls=1))
    seen = []
    agent.tool_map["vision_models"].handler = lambda _: seen.append(True) or "ok"
    assert "预算上限" in agent.chat("查看模型")
    assert seen == [True]
    assert agent.budget_status()["used"]["tool_calls"] == 1
    assert len([m for m in agent.messages if m["role"] == "tool"]) == 3


def test_task_budget_persisted_before_dispatch_and_definition_checked(tmp_path):
    snapshots = []

    def first(_):
        snapshots.append(task.snapshot()["task_budget"]["used"])
        return _tool_call()

    agent, project = _agent(tmp_path, first, "done", budget_limits=BudgetLimits(max_requests=1))
    task = ProjectTask(agent)
    agent.tool_map["vision_models"].handler = lambda _: snapshots.append(
        task.snapshot()["task_budget"]["used"]) or "ok"
    assert "预算上限" in agent.chat("/task 3 查看模型")
    assert [(u["requests"], u["tool_calls"]) for u in snapshots] == [(1, 0), (1, 1)]
    assert task.snapshot()["task_budget"]["used"]["requests"] == 1
    run = task.store.latest_run(project.id)
    run.definition_hash = "old-definition"
    task.store.save_run(run)
    assert "定义已变化" in agent.chat("/resume")
    assert len(agent.llm.calls) == 1
    assert task.store.latest_run(project.id).definition_hash == "old-definition"
    assert "已取消" in agent.chat("/cancel-task")
    assert task.store.latest_run(project.id).status == "cancelled"
    assert task.store.list_steps(run.run_id)[0]["status"] == "cancelled"


def test_different_chat_and_task_cost_limits(tmp_path):
    for chat_price, task_price, label in [(10, 1, "估算费用上限"), (1, 10, "任务累计估算费用上限"),
                                          (10, 0, "估算费用上限")]:
        agent, _ = _agent(tmp_path / str(task_price),
                          budget_limits=BudgetLimits(max_cost=1, input_price_per_million=chat_price),
                          task_budget_limits=BudgetLimits(max_cost=1, input_price_per_million=task_price))

        def first(_messages):
            agent.llm.last_usage = UsageRecord("p", "m", "chat", prompt_tokens=120000,
                                               completion_tokens=0, total_tokens=120000)
            return _tool_call()

        agent.llm.script = [first, "never"]
        assert label in agent.chat("/task 3 查看模型")
        assert len(agent.llm.calls) == 1
        assert agent.budget.task_cost is None
        snapshot = ProjectTask(agent).snapshot()["task_budget"]
        assert snapshot["used"]["estimated_cost"] == (0.12 if task_price == 1 else 1.2)
        assert agent.budget_status()["used"]["estimated_cost"] == (1.2 if chat_price == 10 else 0.12)
