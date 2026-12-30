"""Regression tests for step scope, execution receipts and runtime isolation."""

import json
from pathlib import Path

import pytest

from _fakes import FakeLLM
from luna_industrial.engine.tools import is_failed_result
from luna_industrial.industrial.agent import IndustrialAgent

CHAIN = Path(__file__).resolve().parents[1] / "industrial/chains/defect-inspection.yaml"


def call(tool, **args):
    return {"name": tool, "args": args}


def agent_for(tmp_path, *script, approve=True, **kwargs):
    agent = IndustrialAgent(llm=FakeLLM(list(script)), data_dir=tmp_path,
                            confirm=lambda *_: approve, **kwargs)
    project = agent.projects.create("test", {})
    agent.set_current_project(project.id)
    return agent


def names(request):
    return {t["function"]["name"] for t in request["tools"] or []}


def test_scope_changes_at_each_step_and_restores(tmp_path):
    a = agent_for(tmp_path, {"tool_calls": [call("project_update", patch={"workpiece": "a"})]},
                  {"tool_calls": [call("solution_create", name="first")]}, "done")
    baseline = {t.name for t in a.tools}
    a.set_chain_yaml(CHAIN)
    assert {t.name for t in a.tools} == {"project_update", "project_memory_read"}
    assert is_failed_result(a._execute_tool("solution_create", {"name": "outside"}))
    assert not a.solutions.list(a.current_project_id)
    a.chat("begin")
    assert names(a.llm.calls[0]) == {"project_update", "project_memory_read"}
    assert names(a.llm.calls[1]) == {"vision_models", "solution_create"}
    assert "vision_run" in names(a.llm.calls[2])
    assert {t.name for t in a.tools} == baseline


@pytest.mark.parametrize("approve,reason", [(False, "denied"), (True, "failed")])
def test_rejection_or_bad_arguments_stop_before_proposal(tmp_path, approve, reason):
    first = call("project_update", spec={}) if approve else call("project_update", patch={"workpiece": "a"})
    a = agent_for(tmp_path, {"tool_calls": [first, call("project_update", patch={"workpiece": "b"})]},
                  "must not reach", approve=approve)
    a.set_chain_yaml(CHAIN)
    runtime = a._chain
    answer = a.chat("begin")
    assert len(a.llm.calls) == 1 and "未按成功路径推进" in answer
    assert [(s["id"], s["reason"]) for s in runtime.step_log] == [("s1", reason)]
    assert not a.projects.get(a.current_project_id).spec.get("workpiece")
    assert a._chain is None


@pytest.mark.parametrize("receipt", [
    {"ok": True, "job_id": "j1", "status": "queued", "run_id": None},
    {"ok": True, "run_id": "r1", "status": "failed"},
    {"ok": False, "status": "succeeded", "run_id": "r1"},
])
def test_unverified_trial_goes_to_text_only_handoff(tmp_path, receipt):
    a = agent_for(tmp_path, {"tool_calls": [call("vision_run", model_id="demo", images=["demo.png"])]},
                  "尚未验证")
    a.set_chain_yaml(CHAIN)
    runtime = a._chain
    runtime.advance()
    runtime.advance()
    a.tool_map["vision_run"].handler = lambda _: json.dumps(receipt)
    assert "尚未验证" in a.chat("continue")
    assert [s["id"] for s in runtime.step_log] == ["s1", "s2", "s3", "s6"]
    assert runtime.step_log[2]["reason"] == "failover"
    assert a.llm.calls[1]["tools"] is None


def test_phase_and_empty_scope_cannot_reenable_tools(tmp_path):
    a = agent_for(tmp_path, phase="plan")
    a.set_chain_yaml(CHAIN)
    for _ in range(2):
        a._chain.advance()
    assert "vision_run" not in {t.name for t in a.tools}
    assert is_failed_result(a._execute_tool("vision_run", {}))
    a.set_phase("execute")
    assert "vision_run" in {t.name for t in a.tools}
    a._chain.failover()
    assert a.tools == []
    assert is_failed_result(a._execute_tool("project_update", {"patch": {"workpiece": "blocked"}}))
    a.clear_chain()
    a._tools_enabled = False
    assert is_failed_result(a._execute_tool("system_status", {}))


@pytest.mark.parametrize("action", ["switch", "clear", "restore"])
def test_history_boundary_clears_runtime(tmp_path, action):
    a = agent_for(tmp_path)
    a.todo_list.update([{"content": "previous"}])
    for _ in range(2):
        a._execute_tool("system_status", {"section": "model"})
    a._pending_inputs.append("old")
    a._session_approvals.add("old")
    a._prefill_baseline = 1200
    a.set_chain_yaml(CHAIN)
    if action == "switch":
        a.set_current_project(a.projects.create("other", {}).id)
    elif action == "clear":
        a.clear_current_project()
    else:
        a.replace_history([])
    assert not a.todo_list.items and not a._pending_inputs and not a._session_approvals
    assert a._chain is None and a._prefill_baseline is None
    result = a._execute_tool("system_status", {"section": "model"})
    assert json.loads(result)["model"]["model"] == "fake-model"
    a._execute_tool("system_status", {"section": "model"})
    assert a._execute_tool("system_status", {"section": "model"}).startswith("[doom-loop]")


def test_polling_tools_bypass_doom_loop(tmp_path):
    a = agent_for(tmp_path)
    assert a.tool_map["job_status"].polling and a.tool_map["job_list"].polling
    result = ""
    for _ in range(4):
        result = a._execute_tool("job_status", {"job_id": "missing"})
    assert not result.startswith("[doom-loop]")
    for _ in range(2):
        a._execute_tool("system_status", {"section": "model"})
    assert a._execute_tool("system_status", {"section": "model"}).startswith("[doom-loop]")
