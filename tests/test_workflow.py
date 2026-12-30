"""Generic workflow store and ProjectTask adapter tests."""

from __future__ import annotations

import json
import threading

from _fakes import FakeLLM
from luna_industrial.engine.workflow import (
    WorkflowDefinition,
    WorkflowNode,
    WorkflowRun,
    WorkflowRuntime,
    WorkflowStore,
)
from luna_industrial.industrial.agent import IndustrialAgent
from luna_industrial.industrial.task_runtime import ProjectTask


def test_workflow_store_runs_steps_events_and_idempotency(tmp_path):
    store = WorkflowStore(tmp_path / "workflow.db")
    run = WorkflowRun(
        run_id="wf_1", owner="alice", scope_id="scope-a",
        workflow_key="demo", workflow_version="1", definition_hash="h",
        status="running", rounds=1, round_limit=4,
        projection={"effects": ["a1"]}, metadata={"opaque": {"k": "v"}},
    )
    store.create_run(run)
    loaded = store.latest_run("scope-a")
    assert loaded is not None and loaded.run_id == "wf_1"
    assert loaded.owner == "alice" and loaded.projection == {"effects": ["a1"]}
    assert store.latest_run("scope-a", owner="bob") is None

    loaded.status = "finished"
    loaded.rounds = 2
    store.save_run(loaded)
    assert store.get_run("wf_1").status == "finished"

    first = store.append_event("wf_1", "tool.intent", "alice",
                               idempotency_key="intent:1", payload_ref='{"tool":"x"}')
    again = store.append_event("wf_1", "tool.intent", "alice",
                               idempotency_key="intent:1", payload_ref='{"tool":"x"}')
    assert first == again
    store.append_event("wf_1", "tool.receipt", "alice", idempotency_key="receipt:1")
    events = store.list_events("wf_1")
    assert [e["seq"] for e in events] == [1, 2]
    assert [e["type"] for e in events] == ["tool.intent", "tool.receipt"]

    store.upsert_step({
        "step_run_id": "wf_1:agent:1", "run_id": "wf_1", "step_id": "agent",
        "node_type": "agent", "status": "succeeded", "metadata_json": {"rounds": 2},
    })
    assert store.list_steps("wf_1")[0]["status"] == "succeeded"
    assert len(store.dump_all()["runs"]) == 1
    store.delete_scope("scope-a")
    assert store.latest_run("scope-a") is None
    assert store.list_events("wf_1") == []


def test_workflow_engine_has_no_industrial_fields():
    from pathlib import Path

    source = Path(__file__).resolve().parents[1].joinpath("engine", "workflow.py").read_text(encoding="utf-8")
    for field in ("project_id", "goal_job", "solution_id", "evidence_id"):
        assert field not in source


def _node_definition():
    return WorkflowDefinition(
        key="experiment_goal", version="1", entry="bind",
        nodes={
            "bind": WorkflowNode("bind", "agent", next="approve", handler="bind",
                                 config={"tools": ["experiment_list"], "round_limit": 2}),
            "approve": WorkflowNode("approve", "wait_approval", next="run_job",
                                    config={"operation": "experiment_start", "goal": {"max_fn": 0}}),
            "run_job": WorkflowNode("run_job", "task", next="verify", handler="job",
                                    config={"job_mode": True}),
            "verify": WorkflowNode("verify", "decision", handler="verify",
                                   branches={"met": "end", "missed": "end"}),
            "end": WorkflowNode("end", "end"),
        },
    )


def test_workflow_runtime_nodes_wait_approval_job_and_restart(tmp_path):
    store = WorkflowStore(tmp_path / "workflow.db")
    definition = _node_definition()
    calls = {"bind": 0, "job": 0, "verify": 0}
    job_round = {"n": 0}

    def bind(ctx):
        calls["bind"] += 1
        return {"status": "succeeded", "output": {"solution_id": "s1", "context_id": "c1"}}

    def job(ctx):
        calls["job"] += 1
        if not ctx["job_id"]:
            return {"status": "waiting_job", "job_id": "job_1"}
        job_round["n"] += 1
        if job_round["n"] == 1:
            return {"status": "waiting_job", "job_id": "job_1"}
        return {"status": "succeeded", "output": {"experiment_id": "exp_1"}, "result_ref": "exp_1"}

    def verify(ctx):
        calls["verify"] += 1
        return {"status": "succeeded", "branch": "met", "output": {"met": True}}

    handlers = {"bind": bind, "job": job, "verify": verify}
    runtime = WorkflowRuntime(store, definition, handlers)
    run = runtime.create("alice", "scope-1", metadata={"goal": {"max_fn": 0, "max_fp": 0}})
    run = runtime.advance(run.run_id)
    assert run.status == "waiting_approval"
    assert calls["bind"] == 1
    assert store.list_events(run.run_id)[-1]["type"] == "approval.requested"
    assert run.projection["outputs"]["bind"]["context_id"] == "c1"

    # 未批准前无法继续推进
    assert runtime.advance(run.run_id).status == "waiting_approval"
    run = runtime.resolve_approval(run.run_id, False)
    assert run.status == "paused" and run.pause_reason == "denied"

    # 新建一次，批准后进入作业等待，并在新 Store/Runtime 实例上恢复
    run = runtime.create("alice", "scope-2", metadata={"goal": {"max_fn": 0, "max_fp": 0}})
    run = runtime.advance(run.run_id)
    run = runtime.resolve_approval(run.run_id, True, actor="alice")
    assert run.status == "running" and run.current_step_id == "run_job"
    run = runtime.advance(run.run_id)
    assert run.status == "waiting_job"
    assert calls["job"] == 1
    restarted = WorkflowRuntime(WorkflowStore(tmp_path / "workflow.db"), definition, handlers)
    run = restarted.advance(run.run_id)
    assert run.status == "waiting_job"  # handler 观察到作业仍未完成
    run = restarted.advance(run.run_id)
    assert run.status == "finished"
    assert calls["verify"] == 1
    steps = store.list_steps(run.run_id)
    assert {(s["step_id"], s["status"]) for s in steps} == {
        ("bind", "succeeded"), ("approve", "succeeded"), ("run_job", "succeeded"),
        ("verify", "succeeded"), ("end", "succeeded"),
    }
    types = [event["type"] for event in store.list_events(run.run_id)]
    assert "approval.resolved" in types and "job.submitted" in types and "run.finished" in types
    # 定义与持久化运行不匹配时拒绝继续
    other = WorkflowDefinition(
        key="experiment_goal", version="1", entry="end", nodes={"end": WorkflowNode("end", "end")},
    )
    try:
        WorkflowRuntime(store, other, handlers).advance(run.run_id)
        assert False
    except ValueError:
        pass


def test_workflow_cancel_marks_active_step_and_is_idempotent(tmp_path):
    store = WorkflowStore(tmp_path / "workflow.db")
    definition = _node_definition()
    handlers = {
        "bind": lambda ctx: {"status": "succeeded"},
        "job": lambda ctx: {"status": "waiting_job", "job_id": "j1"},
        "verify": lambda ctx: {"status": "succeeded", "branch": "met"},
    }
    runtime = WorkflowRuntime(store, definition, handlers)
    run = runtime.create("alice", "scope-cancel")
    run = runtime.advance(run.run_id)
    run = runtime.resolve_approval(run.run_id, True)
    run = runtime.advance(run.run_id)
    assert run.status == "waiting_job"
    cancelled = runtime.cancel(run.run_id, actor="alice", reason="user cancelled")
    assert cancelled.status == "cancelled"
    assert store.list_steps(run.run_id)[-1]["status"] == "cancelled"
    again = runtime.cancel(run.run_id)
    assert again.status == "cancelled"
    assert [e["type"] for e in store.list_events(run.run_id)].count("run.state_changed") == 1


def test_workflow_store_concurrent_event_append_keeps_sequence(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    store = WorkflowStore(tmp_path / "workflow.db")
    run = WorkflowRun(
        run_id="wf_concurrent", owner="alice", scope_id="scope-concurrent",
        workflow_key="demo", workflow_version="1", definition_hash="h",
    )
    store.create_run(run)

    def append(i):
        client = WorkflowStore(tmp_path / "workflow.db")
        return client.append_event(
            "wf_concurrent", "tool.intent", "alice",
            idempotency_key=f"intent:{i}", payload_ref=json.dumps({"i": i}),
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        ids = list(pool.map(append, range(24)))
    assert len(set(ids)) == 24
    events = store.list_events("wf_concurrent")
    assert [event["seq"] for event in events] == list(range(1, 25))
    assert len({event["idempotency_key"] for event in events}) == 24


def test_workflow_definition_validation_and_missing_handler(tmp_path):
    import pytest

    with pytest.raises(ValueError):
        WorkflowDefinition(key="bad", version="1", entry="missing", nodes={"end": WorkflowNode("end", "end")})
    with pytest.raises(ValueError):
        WorkflowDefinition(key="bad", version="1", entry="t",
                           nodes={"t": WorkflowNode("t", "task", handler="", next="e"),
                                  "e": WorkflowNode("e", "end")})
    with pytest.raises(ValueError):
        WorkflowDefinition(key="bad", version="1", entry="t",
                           nodes={"t": WorkflowNode("t", "task", handler="x", next="absent"),
                                  "e": WorkflowNode("e", "end")})
    definition = WorkflowDefinition(
        key="missing-handler", version="1", entry="t",
        nodes={"t": WorkflowNode("t", "task", handler="nope", next="e"),
               "e": WorkflowNode("e", "end")},
    )
    store = WorkflowStore(tmp_path / "workflow.db")
    runtime = WorkflowRuntime(store, definition, {})
    run = runtime.create("alice", "scope-3")
    run = runtime.advance(run.run_id)
    assert run.status == "paused" and run.pause_reason == "execution"
    assert store.list_events(run.run_id)[-1]["type"] == "failure.recorded"


def test_project_task_emits_workflow_events_and_step(tmp_path):
    entered = threading.Event()

    def run_tool(_messages):
        entered.set()
        return {"tool_calls": [{"name": "vision_models", "args": {}}]}

    agent = IndustrialAgent(llm=FakeLLM([run_tool]), data_dir=tmp_path)
    project = agent.projects.create("demo")
    agent.set_current_project(project.id)
    assert "暂停" in agent.chat("/task 1 查看模型")
    task = ProjectTask(agent)
    task._load()
    assert task.data["state"] == "paused"
    events = task.store.list_events(task.data["id"])
    types = [event["type"] for event in events]
    assert "run.created" in types
    assert "decision.request" in types
    assert "tool.receipt" in types
    assert "run.state_changed" in types
    steps = task.store.list_steps(task.data["id"])
    assert len(steps) == 1 and steps[0]["node_type"] == "agent"
    assert steps[0]["run_id"] == task.data["id"]
    assert task.store.latest_run(project.id).workflow_key == "agent_task"
