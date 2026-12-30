"""Offline comparison of the actual function schemas supplied to the chat client."""

import json
from pathlib import Path

import pytest

from _fakes import FakeLLM
from luna_industrial.engine.tools import is_failed_result
from luna_industrial.industrial.agent import IndustrialAgent


def make_agent(root, *script, **options):
    options.setdefault("dynamic_tools", True)
    return IndustrialAgent(llm=FakeLLM(list(script)), data_dir=root, **options)


def names(request):
    return {t["function"]["name"] for t in request["tools"] or []}


def call(name, **args):
    return {"name": name, "args": args}


def tool_results(agent):
    return [m["content"] for m in agent.messages if m["role"] == "tool"]


@pytest.mark.parametrize("question,required", [
    ("评估当前项目需求", {"requirements_assess", "project_update"}),
    ("选择检测模型", {"vision_models", "vision_run"}),
    ("复核这批检测结果和误检反馈", {"vision_batch_quality", "vision_inspect_sample", "feedback_create"}),
    ("为什么不能联网搜索", {"system_diagnose", "mcp_test"}),
    ("检查方案部署验收", {"solution_get", "deployment_check", "deployment_accept"}),
    ("相机采集和 PLC 触发", {"camera_capture", "plc_cycle_run"}),
    ("训练数据集并注册权重", {"dataset_import", "training_start", "training_register"}),
    ("联合评审候选方案", {"experiment_list", "inspection_review", "solution_list"}),
])
def test_first_request_coverage(tmp_path, question, required):
    full = make_agent(tmp_path / "full", "ok", dynamic_tools=False)
    scoped = make_agent(tmp_path / "scoped", "ok")
    for agent in (full, scoped):
        agent.chat(question)
    baseline, selected = [a.llm.calls[0] for a in (full, scoped)]
    before, after = [len(json.dumps(r["tools"], ensure_ascii=False)) for r in (baseline, selected)]
    print(question, len(names(baseline)), len(names(selected)), before, after)
    assert required <= names(selected)
    assert "discover_tools" in names(selected) and "discover_tools" not in names(baseline)
    assert after < before * 0.6


def test_discovery_is_lazy_and_batch_scope_is_frozen(tmp_path):
    agent = make_agent(tmp_path,
        {"tool_calls": [call("discover_tools"), call("discover_tools", query="vision"), call("vision_models")]},
        {"tool_calls": [call("vision_models")]}, "done", "ok")
    agent.chat("帮我看看")
    first, second, _ = agent.llm.calls
    assert "vision_models" not in names(first)
    assert "vision_models" in names(second)
    catalog, loaded, denied, success = tool_results(agent)
    assert "vision_models" in json.loads(catalog)["vision"]
    assert "vision_models" in json.loads(loaded)["next_request"]
    assert is_failed_result(denied) and not is_failed_result(success)
    agent.chat("你好")
    assert "vision_models" not in names(agent.llm.calls[-1])


def test_discovery_cannot_expand_denied_tools(tmp_path):
    agent = make_agent(tmp_path, {"tool_calls": [call("discover_tools", query="vision_run")]},
                       {"tool_calls": [call("vision_run")]}, "end", denied_tools={"vision_run"})
    agent.chat("需要别的功能")
    assert all("vision_run" not in names(r) for r in agent.llm.calls)
    assert not json.loads(tool_results(agent)[0])["matched"]
    assert is_failed_result(tool_results(agent)[1])


def test_loading_a_tool_does_not_approve_it(tmp_path):
    approvals = []
    agent = make_agent(tmp_path, {"tool_calls": [call("discover_tools", query="solution_create")]},
                       {"tool_calls": [{"name": "solution_create", "args": {"name": "demo"}}]}, "stop",
                       confirm=lambda name, _: approvals.append(name) or False)
    agent.set_current_project(agent.projects.create("test").id)
    agent.chat("帮我看看")
    assert "solution_create" in names(agent.llm.calls[1])
    assert approvals == ["solution_create"] and is_failed_result(tool_results(agent)[1])
    assert not agent.solutions.list(agent.current_project_id)


def test_steering_and_followup(tmp_path):
    def steer(_):
        agent.steer_input("查看相机状态")
        return {"tool_calls": [call("system_overview")]}
    agent = make_agent(tmp_path, steer, "done", "done", "done")
    agent.chat("你好")
    assert "camera_list" not in names(agent.llm.calls[0])
    assert "camera_list" in names(agent.llm.calls[1])
    agent.chat("继续")
    assert "camera_list" in names(agent.llm.calls[2])
    agent.clear_current_project()
    agent.chat("继续")
    assert "camera_list" not in names(agent.llm.calls[3])


def test_chain_and_disabled_session_ignore_discovery(tmp_path):
    a = make_agent(tmp_path / "chain", {"tool_calls": [call("discover_tools", query="vision")]})
    a.set_chain_yaml(Path(__file__).resolve().parents[1] / "industrial/chains/defect-inspection.yaml")
    a.chat("检测")
    assert names(a.llm.calls[0]) == {"project_memory_read", "project_update"}
    assert is_failed_result(tool_results(a)[0])
    disabled = make_agent(tmp_path / "disabled", "ok", tools_enabled=False)
    disabled.chat("检测")
    assert disabled.llm.calls[0]["tools"] is None


def test_full_catalog_fallback_and_status(tmp_path, monkeypatch):
    monkeypatch.setenv("LUNA_DYNAMIC_TOOLS", "0")
    full = make_agent(tmp_path / "full", "ok", dynamic_tools=None)
    full.chat("你好")
    assert names(full.llm.calls[0]) == set(full.tool_map)
    agent = make_agent(tmp_path / "dynamic", {"tool_calls": [call("system_status", section="tools")]}, "ok")
    agent.chat("当前有哪些工具")
    data = json.loads(tool_results(agent)[0])["tools"]
    assert set(data["advertised"]) == names(agent.llm.calls[0])
    assert "training_start" in data["registered"] and "training_start" not in data["advertised"]
