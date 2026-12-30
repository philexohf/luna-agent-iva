"""Generic workflow store and ProjectTask adapter tests."""

from __future__ import annotations

import threading

from _fakes import FakeLLM
from luna_industrial.engine.workflow import WorkflowRun, WorkflowStore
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
