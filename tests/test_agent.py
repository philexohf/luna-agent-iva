"""IndustrialAgent：装配、工具循环、确认闸门、项目切换、流程编排。"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw

from luna_industrial.engine.tools import is_failed_result
from luna_industrial.engine.orchestration import load_chain_yaml
from luna_industrial.industrial.agent import IndustrialAgent
from luna_industrial.industrial.chat import auto_confirm, deny_confirm

from _fakes import FakeLLM


def _make_agent(tmp_path, script, confirm=auto_confirm, project=True):
    agent = IndustrialAgent(
        llm=FakeLLM(script),
        data_dir=tmp_path / "data",
        user_id="default",
        confirm=confirm,
        max_turns=6,
    )
    p = agent.projects.create("连接器端子", {"workpiece": "端子"})
    if project:
        agent.set_current_project(p.id)
    return agent, p


def _img(ws: Path, name: str, dark=False):
    img = Image.new("RGB", (120, 120), (128, 128, 128))
    if dark:
        ImageDraw.Draw(img).rectangle([20, 20, 59, 59], fill=(5, 5, 5))
    img.save(ws / name)


def test_agent_assembly_and_boundary(tmp_path):
    agent, p = _make_agent(tmp_path, [])
    names = {t.name for t in agent.tools}
    assert {"project_open", "vision_run", "solution_export", "run_get"} <= names
    assert {"read", "grep", "list", "run", "edit", "write"} <= names
    prompt = agent._build_system_prompt()
    assert "连接器端子" in prompt
    assert "RunRecord" in prompt
    assert agent.state_machine.value == "executing"
    assert agent.current_project_id == p.id


def test_prompt_layers_survive_project_switch(tmp_path):
    agent, project = _make_agent(tmp_path, [], project=False)
    assert "闲聊和通用咨询直接回答" in agent.system_prompt
    agent.set_current_project(project.id)
    prompt = agent.system_prompt
    layers = ["## 你是露娜", "## 交流时", "## 工业视觉检测搭档", "连接器端子",
              "## 执行边界", "## 关键规则提醒"]
    offsets = [prompt.index(layer) for layer in layers]
    assert offsets == sorted(offsets)
    assert prompt.count("## 你是露娜") == 1


def test_prompt_fallback_keeps_safety_and_evidence(tmp_path, monkeypatch):
    from luna_industrial.industrial import agent as agent_module

    monkeypatch.setattr(agent_module, "_PROMPT_DIR", tmp_path)
    (tmp_path / "safety.md").write_text("  ", encoding="utf-8")
    agent, _ = _make_agent(tmp_path, [])
    assert "RunRecord" in agent.system_prompt
    assert "不得绕过拒绝" in agent.system_prompt
    assert "当前阶段：execute" in agent.system_prompt


def test_prompt_tracks_phase_and_registered_tools(tmp_path):
    agent, _ = _make_agent(tmp_path, [])
    agent.set_phase("plan")
    assert "当前阶段：plan" in agent.system_prompt
    assert "当前阶段：execute" not in agent.system_prompt
    assert "vision_run" not in {tool.name for tool in agent.tools}
    agent.set_phase("execute")
    assert "当前阶段：execute" in agent.system_prompt
    assert "当前阶段：plan" not in agent.system_prompt
    assert "vision_run" in {tool.name for tool in agent.tools}


def test_tool_loop_records_run_and_audit(tmp_path):
    script = [
        {"tool_calls": [{"name": "vision_run", "args": {"model_id": "builtin-anomaly-v1", "images": ["ng.png"]}}]},
        "检测完成：已生成 RunRecord，工件判定为 NG。",
    ]
    agent, p = _make_agent(tmp_path, script)
    _img(agent.projects.workspace(p.id), "ng.png", dark=True)
    answer = agent.chat("请试跑检测")
    assert "检测完成" in answer
    runs = agent.runs.list(p.id)
    assert len(runs) == 1 and runs[0].status == "succeeded"
    assert runs[0].results[0]["verdict"] == "NG"
    assert agent.state_machine.value == "idle"
    traces = agent.projects.list_traces(p.id)
    assert any(t["type"] == "tool_call" for t in traces)
    assert any(t["type"] == "user_msg" for t in traces)
    # autosave 落盘
    saved = agent.sessions.load_autosave(p.id)
    assert any(m.get("role") == "user" for m in saved)
    audit_items = agent._audit.query(days=1, limit=50, user_id="default")
    assert any(item["event_type"] == "tool_done" and item["target"] == "vision_run" for item in audit_items)


def test_confirm_denied_is_failed_and_recorded(tmp_path):
    script = [
        {"tool_calls": [{"name": "solution_create", "args": {"name": "未授权方案", "spec": {}}}]},
        "方案未创建，因为审批被拒绝。",
    ]
    agent, p = _make_agent(tmp_path, script, confirm=deny_confirm)
    agent.chat("创建方案")
    assert agent.solutions.list(p.id) == []
    tool_msgs = [m["content"] for m in agent.messages if m.get("role") == "tool"]
    assert tool_msgs and tool_msgs[0].startswith("安全拒绝") and is_failed_result(tool_msgs[0])
    audit_items = agent._audit.query(days=1, limit=50, user_id="default")
    done = [i for i in audit_items if i["event_type"] == "tool_done" and i["target"] == "solution_create"]
    assert done and done[-1]["outcome"] == "failed"


def test_project_switch_rebuilds_context_and_tools(tmp_path):
    agent = IndustrialAgent(
        llm=FakeLLM(["第一项目回答", "第二项目回答"]),
        data_dir=tmp_path / "data",
        confirm=auto_confirm,
        max_turns=4,
    )
    p1 = agent.projects.create("项目一", {"workpiece": "A"})
    p2 = agent.projects.create("项目二", {"workpiece": "B"})
    agent.set_current_project(p1.id)
    agent.projects.update_memory(p1.id, "已验证结论", "run_p1: 阈值 0.5")
    agent.chat("你好")
    assert any(m.get("role") == "assistant" for m in agent.messages)
    agent.set_current_project(p2.id)
    assert agent.messages == []
    assert "项目二" in agent._build_system_prompt()
    assert "run_p1" not in agent._build_system_prompt()
    ws2 = str(agent.projects.workspace(p2.id))
    read_tool = next(t for t in agent.tools if t.name == "read")
    out = read_tool.handler({"path": "../" + Path(ws2).name})
    assert is_failed_result(out) or "越出" in out or "不存在" in out


def test_chain_yaml_loads_and_binds_tools(tmp_path):
    chain_path = Path(__file__).resolve().parents[1] / "industrial" / "chains" / "defect-inspection.yaml"
    chain = load_chain_yaml(str(chain_path))
    assert chain.id == "defect-inspection"
    assert list(chain.steps) == ["s1", "s2", "s3", "s4", "s5", "s6"]
    agent, p = _make_agent(tmp_path, [{"tool_calls": [{"name": "project_update", "args": {"patch": {"cycle_time_ms": 200}}}]}, "流程完成"])
    missing = [tool for step in chain.steps.values() for tool in (step.tools or []) if tool not in agent.tool_map]
    assert missing == []
    agent.set_chain_yaml(chain_path)
    answer = agent.chat("开始方案流程")
    assert "流程完成" in answer
    assert agent.projects.get(p.id).spec["cycle_time_ms"] == 200


def test_engine_tool_gated_by_confirm(tmp_path):
    agent, p = _make_agent(
        tmp_path,
        [{"tool_calls": [{"name": "run", "args": {"command": "python -c \"print(1)\""}}]}, "被拒绝"],
        confirm=deny_confirm,
    )
    agent.chat("执行命令")
    tool_msgs = [m["content"] for m in agent.messages if m.get("role") == "tool"]
    assert tool_msgs and is_failed_result(tool_msgs[0])
